"""Isolated experimental down-projection LoRA for offload slots; not integrated."""
import numpy as np
import mlx.core as mx

def down_delta(x, slots, slot_to_expert, a, b, scale):
    """x [..., 1, 1, in], slots [..., 1]; snapshot mapping before deferred eval."""
    snapshot=np.array(slot_to_expert,dtype=np.int32,copy=True)
    actual=np.asarray(slots,dtype=np.int32)
    if np.any(actual<0) or np.any(actual>=len(snapshot)):
        raise ValueError('invalid expert cache slot')
    ids=snapshot[actual]
    if np.any(ids<0) or np.any(ids>=a.shape[0]):
        raise ValueError('uninitialized expert cache slot')
    if a.ndim!=3 or b.ndim!=3 or a.shape[0]!=b.shape[0] or a.shape[1]!=b.shape[2]:
        raise ValueError('invalid expert LoRA factors')
    expert_ids=mx.array(ids,dtype=mx.uint32)
    # Slots can be sorted while their mapped expert IDs are not. The gather
    # must therefore use the unsorted kernel, retaining input/output order.
    z=mx.gather_mm(x.astype(mx.float32),a.astype(mx.float32).swapaxes(-1,-2),rhs_indices=expert_ids,sorted_indices=False)
    return mx.gather_mm(z,b.astype(mx.float32).swapaxes(-1,-2),rhs_indices=expert_ids,sorted_indices=False)*scale
