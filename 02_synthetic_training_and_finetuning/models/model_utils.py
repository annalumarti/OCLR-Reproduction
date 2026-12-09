import torch
import einops
import numpy as np
import torch.nn as nn


def build_time_grid(frames, device=None):
    grid = np.linspace(-1., 1., num=frames)
    grid = np.reshape(grid, [frames, -1])
    grid = np.expand_dims(grid, axis=0)
    grid = grid.astype(np.float32)

    return torch.from_numpy(grid).to(device=device)


def build_spacetime_grid(frames, resolution, device=None):
    ranges = [np.linspace(-1., 1., num=frames)] + [
        np.linspace(-1., 1., num=res)
        for res in resolution
    ]

    grid = np.meshgrid(
        *ranges,
        sparse=False,
        indexing="ij"
    )

    grid = np.stack(grid, axis=-1)

    grid = np.reshape(
        grid,
        [frames, resolution[0], resolution[1], -1]
    )

    grid = np.expand_dims(grid, axis=0)
    grid = grid.astype(np.float32)

    return torch.from_numpy(grid).to(device=device)


class SoftTimeEmbed(nn.Module):

    def __init__(self, hidden_size):
        super(SoftTimeEmbed, self).__init__()

        self.proj = nn.Linear(1, hidden_size)

        self.register_buffer(
            "grid",
            build_time_grid(5),
            persistent=False
        )

    def forward(self, inputs, frames):

        if self.grid.size()[1] != frames:
            self.grid = build_time_grid(
                frames,
                device=inputs.device
            )

        grid = self.grid.to(
            device=inputs.device,
            dtype=self.proj.weight.dtype
        )

        b = inputs.size()[0]

        inputs = einops.rearrange(
            inputs,
            'b q t c -> (b q) t c'
        )

        inputs = inputs + self.proj(grid)

        inputs = einops.rearrange(
            inputs,
            '(b q) t c -> b q t c',
            b=b
        )

        return inputs


class SoftPositionTimeEmbed(nn.Module):

    def __init__(self, hidden_size):
        super(SoftPositionTimeEmbed, self).__init__()

        self.proj = nn.Linear(3, hidden_size)

        self.register_buffer(
            "grid",
            build_spacetime_grid(5, (8, 14)),
            persistent=False
        )

    def forward(self, inputs, frames, resolution):

        expected_shape = (
            frames,
            resolution[0],
            resolution[1]
        )

        if self.grid.size()[1:4] != expected_shape:

            self.grid = build_spacetime_grid(
                frames,
                resolution,
                device=inputs.device
            )

        grid = self.grid.to(
            device=inputs.device,
            dtype=self.proj.weight.dtype
        )

        return inputs + self.proj(grid)


def attn_mask(frames, resolution, device=None):

    vec = torch.unsqueeze(
        torch.unsqueeze(
            torch.arange(frames, device=device) + 1,
            1
        ),
        2
    )

    vec = vec.expand(
        frames,
        resolution[0],
        resolution[1]
    )

    vec = torch.reshape(
        vec,
        [vec.shape[0] * vec.shape[1] * vec.shape[2]]
    )

    mask = (
        vec.reshape(1, -1) - vec.reshape(-1, 1)
    ) == 0

    return mask
