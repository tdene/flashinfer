"""Rows checkpointing SSU (``algorithm="rows"``): float32 state, one token per step.

The tensor-core checkpointing paths are compared against a Triton reference that shares their
bfloat16 roundings, at ``rtol=2e-2, atol=5e-1``. The rows path does its arithmetic in float32, so
it is held to a float64 recurrence at float32 tolerances over many steps, across write steps,
padded rows and the tensor layouts a serving stack hands over (int64 slots, bfloat16 dt / D /
dt_bias, x / B / C as views into a wider row, ring cursors as strided views).
"""

import pytest
import torch

from flashinfer.mamba import (
    allocate_checkpointing_ssu_rows_scratch,
    allocate_checkpointing_ssu_scratch,
    checkpointing_ssu,
)

BF16, F32, F64 = torch.bfloat16, torch.float32, torch.float64


class _Problem:
    def __init__(self, *, nheads=16, ngroups=2, dim=64, dstate=128, window=16, rows=7, slots=11,
                 index_dtype=torch.int64, scalar_dtype=BF16, tracker_stride=None, seed=0):  # fmt: skip
        self.H, self.G, self.P, self.N, self.W = nheads, ngroups, dim, dstate, window
        self.L, self.rows, self.slots = window + 1, rows, slots
        self.index_dtype, self.scalar_dtype = index_dtype, scalar_dtype
        g = torch.Generator(device="cuda").manual_seed(seed)
        rand = lambda *shape: torch.randn(*shape, generator=g, device="cuda")
        self.rand = rand
        self.A_head = -torch.exp(rand(nheads))
        self.dt_bias_head = rand(nheads).to(scalar_dtype)
        self.D_head = rand(nheads).to(scalar_dtype)
        self.state = rand(slots, nheads, dim, dstate)
        self.x_cache = torch.zeros(
            slots, nheads, self.L, dim, dtype=BF16, device="cuda"
        )
        self.B_cache = torch.zeros(
            slots, ngroups, self.L, dstate, dtype=BF16, device="cuda"
        )
        self.dt_cache = torch.zeros(slots, nheads, self.L, dtype=F32, device="cuda")
        if tracker_stride is None:
            self.ring_start = torch.zeros(slots, dtype=torch.int32, device="cuda")
            self.pnat = torch.zeros(slots, dtype=torch.int32, device="cuda")
        else:
            # Columns 0 and 1 of one buffer whose rows are `tracker_stride` apart, as for cursors
            # kept inside a per-slot cache page. The gaps hold an in-range value, so a kernel
            # that ignored the stride would read valid but wrong cursors.
            buf = torch.empty(
                (slots - 1) * tracker_stride + 2, dtype=torch.int32, device="cuda"
            )
            buf[: min(buf.numel(), 2 * slots + 2)] = 1
            page = buf.as_strided((slots, 2), (tracker_stride, 1))
            page.zero_()
            self.ring_start, self.pnat = page[:, 0], page[:, 1]
        self.scratch = allocate_checkpointing_ssu_rows_scratch(rows, nheads, "cuda")
        self.out = torch.empty(rows, 1, nheads, dim, dtype=BF16, device="cuda")
        self.row_slot = torch.randperm(slots, generator=g, device="cuda")[:rows]
        self.ref = self.state.to(F64)

    def new_token(self):
        """x | B | C as views into one wider row, dt at the end of another."""
        H, G, P, N = self.H, self.G, self.P, self.N
        self.xbc = self.rand(self.rows, 1, H * P + 2 * G * N + 16).to(BF16)
        self.xbc[..., H * P :] /= 4
        self.dt_row = self.rand(self.rows, 1, H + 24).to(self.scalar_dtype)
        x, B, C, _ = torch.split(self.xbc, [H * P, G * N, G * N, 16], dim=-1)
        self.x, self.B, self.C = (
            x.view(-1, 1, H, P),
            B.view(-1, 1, G, N),
            C.view(-1, 1, G, N),
        )
        self.dt = self.dt_row[..., 8 : 8 + H]

    def same_token(self, other):
        """Take the token `other` drew, so that two problems decode the same sequence."""
        self.xbc, self.dt_row = other.xbc, other.dt_row
        self.x, self.B, self.C, self.dt = other.x, other.B, other.C, other.dt

    def step(self, live, **kwargs):
        H, P, N = self.H, self.P, self.N
        slots = torch.where(live, self.row_slot, -1).to(self.index_dtype)
        self.out.fill_(123.0)
        call = dict(
            D=self.D_head[:, None].expand(H, P), dt_bias=self.dt_bias_head[:, None].expand(H, P),
            dt_softplus=True, state_batch_indices=slots, pad_slot_id=-1, algorithm="rows",
            rows_scratch=self.scratch,
        )  # fmt: skip
        call.update(kwargs)
        checkpointing_ssu(
            self.state, self.x_cache, self.B_cache, self.dt_cache, self.ring_start, self.pnat,
            self.x, self.dt[..., None].expand(-1, -1, -1, P),
            self.A_head.view(-1, 1, 1).expand(H, P, N), self.B, self.C, self.out, **call,
        )  # fmt: skip
        return slots

    def advance(self, slots, mask=None):
        """Host bookkeeping after a step, as the op's ring contract asks of the caller."""
        s = slots[slots >= 0].long()
        k = self.pnat[s]
        wrote = k + 1 > self.W
        if mask is not None:  # an early fold: asked for, and the ring held something
            wrote |= (mask[s] != 0) & (k >= 1)
        self.ring_start[s] = torch.where(
            wrote, (self.ring_start[s] + k) % self.L, self.ring_start[s]
        )
        self.pnat[s] = torch.where(wrote, torch.ones_like(k), k + 1)
        return s, wrote, k

    def reference(self, live):
        """Advance the float64 recurrence for the live rows; returns their outputs."""
        s = self.row_slot[live]
        hpg = self.H // self.G
        d = self.dt[live, 0].float() + self.dt_bias_head.float()
        # dt' as the kernel defines it: float32 log(exp(x) + 1), identity above 20.
        dtp = torch.where(d <= 20, torch.log(torch.exp(d) + 1), d).to(F64)
        x = self.x[live, 0].to(F64)
        Bh = self.B[live, 0].to(F64).repeat_interleave(hpg, 1)
        Ch = self.C[live, 0].to(F64).repeat_interleave(hpg, 1)
        decay = torch.exp(dtp * self.A_head.to(F64))
        new = (
            self.ref[s] * decay[..., None, None]
            + (dtp[..., None, None] * Bh[:, :, None, :]) * x[..., None]
        )
        self.ref[s] = new
        return (new * Ch[:, :, None, :]).sum(-1) + self.D_head.to(F64)[
            None, :, None
        ] * x


def _run(problem, steps, **kwargs):
    """Decode `steps` tokens against the recurrence."""
    p = problem
    start = torch.arange(p.rows, device="cuda") % 4  # rows join over the first steps
    writes, flips, total = 0, 0, 0
    for step in range(steps):
        live = start <= step
        p.new_token()
        state_before = p.state.clone()
        slots = p.step(live, **kwargs)
        y_ref = p.reference(live)
        s, wrote, _ = p.advance(slots)

        # Within one bf16 ulp of the reference, plus float32-level slack on the terms that
        # cancel (an output near zero carries many bf16 ulps of float32 rounding).
        y = p.out[live, 0]
        err = (y.to(F64) - y_ref).abs()
        assert (err <= y_ref.abs() * 2.0**-7 + 1e-5 * y_ref.abs().max()).all(), (
            f"step {step}"
        )
        flips += int((y != y_ref.to(BF16)).sum())
        total += y.numel()
        writes += int(wrote.sum())
        untouched = torch.ones(p.slots, dtype=torch.bool, device="cuda")
        untouched[s[wrote]] = False
        assert torch.equal(p.state[untouched], state_before[untouched]), (
            "state changed off a write"
        )
        if not kwargs.get("zero_pad_output", False):
            assert (p.out[~live] == 123.0).all()
        else:
            assert (p.out[~live] == 0).all()
    assert writes > 0
    assert flips / total < 5e-3, (
        f"{flips}/{total} bf16 outputs differ from the float64 recurrence"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(window=4),
        dict(window=1),
        dict(nheads=64, ngroups=8, rows=5, slots=6),
        dict(index_dtype=torch.int32, scalar_dtype=F32),
        # 8 lanes per state row instead of 16.
        dict(window=8, dstate=64, index_dtype=torch.int32, scalar_dtype=F32),
    ],
)
def test_rows_matches_float64_recurrence(kwargs):
    p = _Problem(**kwargs)
    _run(p, steps=3 * p.W + 6)


@pytest.mark.parametrize("zero_pad_output", [False, True])
def test_rows_padded_rows(zero_pad_output):
    p = _Problem(window=4)
    _run(p, steps=14, zero_pad_output=zero_pad_output)


def test_rows_blocks_claim_several_units():
    """More (row, head) units than resident blocks: every block of the main claims several."""
    p = _Problem(window=4, nheads=16, rows=40, slots=48)
    _run(p, steps=14, rows_ctas_per_sm=1, zero_pad_output=True)


@pytest.mark.parametrize(
    "prefetch,ctas_per_sm",
    # 16 blocks per SM are more than the 8 the main kernel is built for: they run as 8.
    [(1, 1), (2, 4), (4, 2), (2, 16)],
)
def test_rows_launch_knobs_agree(prefetch, ctas_per_sm):
    """A launch knob changes no stored bit."""
    # 640 units: more than one per block at 1, 2 and 4 blocks per SM on today's devices.
    kwargs = dict(window=4, rows=40, slots=48, seed=5)
    base, knob = _Problem(**kwargs), _Problem(**kwargs)
    start = torch.arange(base.rows, device="cuda") % 3  # ring lengths differ in a step
    for step in range(2 * base.W + 3):
        live = start <= step
        base.new_token()
        knob.same_token(base)
        base.advance(base.step(live))
        knob.advance(
            knob.step(live, rows_prefetch_rows=prefetch, rows_ctas_per_sm=ctas_per_sm)
        )
        assert torch.equal(base.out, knob.out), f"step {step}"
    for name in ("state", "x_cache", "B_cache", "dt_cache"):
        assert torch.equal(getattr(base, name), getattr(knob, name)), name


@pytest.mark.parametrize(
    "tracker_stride",
    # Slot 3 * the larger stride is beyond 2**31: an int32 cursor index would overflow.
    [3, 3 * 2**28],
    ids=["tracker_stride3", "tracker_stride_gt_int32"],
)
def test_rows_strided_trackers(tracker_stride):
    """ring_start / prev_num_accepted_tokens as strided views give the bits of contiguous ones."""
    kwargs = dict(window=4, rows=4, slots=4, seed=7)
    tracker_bytes = ((kwargs["slots"] - 1) * tracker_stride + 2) * 4
    if torch.cuda.mem_get_info()[0] < tracker_bytes + (4 << 30):
        pytest.skip(
            f"needs {tracker_bytes / 2**30:.0f} GiB free for the tracker buffer"
        )
    base = _Problem(**kwargs)
    strided = _Problem(tracker_stride=tracker_stride, **kwargs)
    assert strided.ring_start.stride(0) == strided.pnat.stride(0) == tracker_stride
    start = torch.arange(base.rows, device="cuda") % 3  # the slots' cursors differ
    for step in range(3 * base.W + 3):
        live = start <= step
        base.new_token()
        strided.same_token(base)
        base.advance(base.step(live))
        strided.advance(strided.step(live))
        assert torch.equal(base.out, strided.out), f"step {step}"
    assert torch.equal(base.state, strided.state)
    for name in ("x_cache", "B_cache", "dt_cache", "ring_start", "pnat"):
        assert torch.equal(getattr(base, name), getattr(strided, name)), name


def test_rows_fold_mask_spreads_the_folds():
    """With a mask a slot folds when asked (its ring holding something), not only when full.

    The mask asks slot s on the steps congruent to s mod W, so rows that start together fold on
    different steps: every step folds its share of them, none folds them all.
    """
    p = _Problem(window=4, rows=8, slots=8, seed=11)
    p.row_slot = torch.arange(p.slots, device="cuda")
    live = torch.ones(p.rows, dtype=torch.bool, device="cuda")
    mask = torch.zeros(p.slots, dtype=torch.int32, device="cuda")
    slot_phase = torch.arange(p.slots, device="cuda") % p.W
    folds_per_step = []
    for step in range(4 * p.W + 3):
        p.new_token()
        state_before = p.state.clone()
        slots = p.step(live, rows_fold_mask=mask)
        y_ref = p.reference(live)
        s, wrote, _ = p.advance(slots, mask)
        mask.copy_((slot_phase == (step + 1) % p.W).int())
        err = (p.out[:, 0].to(F64) - y_ref).abs()
        assert (err <= y_ref.abs() * 2.0**-7 + 1e-5 * y_ref.abs().max()).all(), (
            f"step {step}"
        )
        assert torch.equal(p.state[s[~wrote]], state_before[s[~wrote]])
        assert (p.state[s[wrote]] != state_before[s[wrote]]).any() or not wrote.any()
        assert torch.equal(wrote, (slot_phase == step % p.W) & (step >= 1)), (
            f"step {step}"
        )
        folds_per_step.append(int(wrote.sum()))
    assert max(folds_per_step) == p.rows // p.W


def test_rows_state_after_write_matches_recurrence():
    """After a write the stored state is the recurrence's state one token back."""
    p = _Problem(window=4, rows=3, slots=3)
    live = torch.ones(p.rows, dtype=torch.bool, device="cuda")
    for _ in range(13):
        before = p.ref.clone()
        p.new_token()
        slots = p.step(live)
        p.reference(live)
        s, wrote, _ = p.advance(slots)
        if wrote.any():
            got, want = p.state[s[wrote]].to(F64), before[s[wrote]]
            assert ((got - want).abs().max() / want.abs().max()) < 2e-6


def test_rows_cuda_graph_replay():
    p = _Problem(window=4, rows=4, slots=5)
    live = torch.ones(p.rows, dtype=torch.bool, device="cuda")
    p.new_token()
    slots = p.step(live)  # warm the JIT outside capture; this is a real first token
    p.reference(live)
    p.advance(slots)
    H, P, N = p.H, p.P, p.N
    x_buf, dt_buf = p.xbc.clone(), p.dt_row.clone()
    x, B, C, _ = torch.split(x_buf, [H * P, p.G * N, p.G * N, 16], dim=-1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        checkpointing_ssu(
            p.state, p.x_cache, p.B_cache, p.dt_cache, p.ring_start, p.pnat,
            x.view(-1, 1, H, P), dt_buf[..., 8 : 8 + H, None].expand(-1, -1, -1, P),
            p.A_head.view(-1, 1, 1).expand(H, P, N), B.view(-1, 1, p.G, N), C.view(-1, 1, p.G, N),
            p.out, D=p.D_head[:, None].expand(H, P), dt_bias=p.dt_bias_head[:, None].expand(H, P),
            dt_softplus=True, state_batch_indices=slots, pad_slot_id=-1, algorithm="rows",
            rows_scratch=p.scratch,
        )  # fmt: skip
    for step in range(12):
        p.new_token()
        x_buf.copy_(p.xbc)
        dt_buf.copy_(p.dt_row)
        graph.replay()
        y_ref = p.reference(live)
        p.advance(slots)
        err = (p.out[:, 0].to(F64) - y_ref).abs()
        assert (err <= y_ref.abs() * 2.0**-7 + 1e-5 * y_ref.abs().max()).all(), (
            f"replay {step}"
        )


@pytest.mark.parametrize("enable_pdl", [False, True], ids=["no_pdl", "pdl"])
def test_rows_calls_back_to_back(enable_pdl):
    """Two calls on one state, replayed as one CUDA graph, store what two separate steps store.

    The second call's main loads state ahead of its wait, so the first call's main, which may
    fold that state, must have ended by then, in a module built with ``enable_pdl`` too.
    """
    kwargs = dict(window=4, rows=8, slots=8, seed=13)
    base, pair = _Problem(**kwargs), _Problem(**kwargs)
    # Rows join over the first steps, so that folds fall on either call of a pair.
    start = torch.arange(base.rows, device="cuda") % 3
    H, P, N, G = pair.H, pair.P, pair.N, pair.G
    base.new_token()
    pair.same_token(base)
    base.advance(base.step(start <= 0))
    # Builds the module outside the capture.
    pair.advance(pair.step(start <= 0, enable_pdl=enable_pdl))
    assert torch.equal(base.out, pair.out)

    xbc = [torch.empty_like(base.xbc) for _ in range(2)]
    dt_row = [torch.empty_like(base.dt_row) for _ in range(2)]
    slots = [
        torch.empty(pair.rows, dtype=pair.index_dtype, device="cuda") for _ in range(2)
    ]
    cursors = [
        (torch.empty_like(pair.ring_start), torch.empty_like(pair.pnat))
        for _ in range(2)
    ]
    outs = [torch.empty_like(pair.out) for _ in range(2)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(2):
            x, B, C, _ = torch.split(xbc[i], [H * P, G * N, G * N, 16], dim=-1)
            checkpointing_ssu(
                pair.state, pair.x_cache, pair.B_cache, pair.dt_cache, *cursors[i],
                x.view(-1, 1, H, P), dt_row[i][..., 8 : 8 + H, None].expand(-1, -1, -1, P),
                pair.A_head.view(-1, 1, 1).expand(H, P, N), B.view(-1, 1, G, N),
                C.view(-1, 1, G, N), outs[i], D=pair.D_head[:, None].expand(H, P),
                dt_bias=pair.dt_bias_head[:, None].expand(H, P), dt_softplus=True,
                state_batch_indices=slots[i], pad_slot_id=-1, algorithm="rows",
                rows_scratch=pair.scratch, enable_pdl=enable_pdl,
            )  # fmt: skip
    for first in range(1, 8 * base.W, 2):
        want = []
        for i in range(2):
            base.new_token()
            step_slots = base.step(start <= first + i)
            want.append(base.out.clone())
            base.advance(step_slots)
            # The pair's call and its host bookkeeping, which needs the cursors only.
            xbc[i].copy_(base.xbc)
            dt_row[i].copy_(base.dt_row)
            slots[i].copy_(step_slots)
            cursors[i][0].copy_(pair.ring_start)
            cursors[i][1].copy_(pair.pnat)
            pair.advance(step_slots)
            outs[i].fill_(123.0)
        graph.replay()
        for i in range(2):
            assert torch.equal(outs[i], want[i]), f"step {first + i}"
    for name in ("state", "x_cache", "B_cache", "dt_cache"):
        assert torch.equal(getattr(base, name), getattr(pair, name)), name


@pytest.mark.parametrize(
    "case",
    [
        "no_scratch",
        "scratch_with_monolith",
        "mask_with_monolith",
        "zero_pad_with_monolith",
        "two_kernel_scratch",
        "rand_seed",
        "d_split",
    ],
)
def test_rows_rejects_what_it_does_not_take(case):
    """Inputs the rows path does not honor raise before any kernel is built or launched."""
    p = _Problem(window=4, rows=3, slots=3)
    mask = torch.zeros(p.slots, dtype=torch.int32, device="cuda")
    cb_scaled, cumAdt_vec, cb_old = allocate_checkpointing_ssu_scratch(
        p.rows, p.H, 1, p.W, BF16, "cuda"
    )
    rows_only = "only used by algorithm='rows'"
    not_taken = "the rows path takes float32 state"
    kwargs, match = {
        "no_scratch": (dict(rows_scratch=None), "requires rows_scratch"),
        "scratch_with_monolith": (dict(algorithm="monolith"), rows_only),
        "mask_with_monolith": (
            dict(algorithm="monolith", rows_scratch=None, rows_fold_mask=mask),
            rows_only,
        ),
        "zero_pad_with_monolith": (
            dict(algorithm="monolith", rows_scratch=None, zero_pad_output=True),
            rows_only,
        ),
        "two_kernel_scratch": (
            dict(cb_scaled=cb_scaled, cumAdt_vec=cumAdt_vec, cb_old=cb_old),
            "mutually exclusive",
        ),
        "rand_seed": (
            dict(rand_seed=torch.zeros(1, dtype=torch.int64, device="cuda")),
            not_taken,
        ),
        "d_split": (dict(d_split=2), not_taken),
    }[case]
    p.new_token()
    state_before = p.state.clone()
    with pytest.raises(ValueError, match=match):
        p.step(torch.ones(p.rows, dtype=torch.bool, device="cuda"), **kwargs)
    assert torch.equal(p.state, state_before)
