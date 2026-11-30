import torch
import triton
import triton.language as tl


@triton.jit
def reduce_test(
    x_ptr,
    w_ptr,
    y_ptr,
    NUM_ROWS: tl.constexpr,
    D: tl.constexpr,
    ROWS_TILE_SIZE: tl.constexpr,
):
    row_tile_idx = tl.program_id(axis=0)

    x_block_ptr = tl.make_block_ptr(
        base=x_ptr,
        shape=(NUM_ROWS, D),
        strides=(D, 1),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0),
        block_shape=(ROWS_TILE_SIZE, D),
        order=(1, 0),
    )

    w_block_ptr = tl.make_block_ptr(
        base=w_ptr,
        shape=(D,),
        strides=(1,),
        offsets=(0,),
        block_shape=(D,),
        order=(0,),
    )

    y_block_ptr = tl.make_block_ptr(
        base=y_ptr,
        shape=(NUM_ROWS,),
        strides=(1,),
        offsets=(row_tile_idx * ROWS_TILE_SIZE,),
        block_shape=(ROWS_TILE_SIZE,),
        order=(0,),
    )

    row = tl.load(
        x_block_ptr,
        boundary_check=(0, 1),
        padding_option="zero",
    )

    weight = tl.load(
        w_block_ptr,
        boundary_check=(0,),
        padding_option="zero",
    )

    # row:                (ROWS_TILE_SIZE, D)
    # weight[None, :]:    (1, D)
    # product:            (ROWS_TILE_SIZE, D)
    # output after sum:   (ROWS_TILE_SIZE,)
    output = tl.sum(
        row * weight[None, :],
        axis=1,
    )

    tl.store(
        y_block_ptr,
        output,
        boundary_check=(0,),
    )


def main():
    NUM_ROWS = 64
    D = 32
    ROWS_TILE_SIZE = 16

    torch.manual_seed(0)

    x = torch.rand(
        (NUM_ROWS, D),
        device="cuda",
        dtype=torch.float32,
    )

    weight = torch.rand(
        (D,),
        device="cuda",
        dtype=torch.float32,
    )

    y = torch.empty(
        (NUM_ROWS,),
        device="cuda",
        dtype=torch.float32,
    )

    # Number of Triton program instances.
    grid = (triton.cdiv(NUM_ROWS, ROWS_TILE_SIZE),)

    # Correct Triton launch syntax: kernel[grid](arguments...)
    reduce_test[grid](
        x,
        weight,
        y,
        NUM_ROWS=NUM_ROWS,
        D=D,
        ROWS_TILE_SIZE=ROWS_TILE_SIZE,
        num_warps=4,
    )

    torch.cuda.synchronize()

    reference = (x * weight[None, :]).sum(dim=1)

    print("allclose:", torch.allclose(
        y,
        reference,
        rtol=1e-4,
        atol=1e-4,
    ))
    print("maximum difference:", (y - reference).abs().max().item())
    print("PyTorch result:", reference)


if __name__ == "__main__":
    main()
