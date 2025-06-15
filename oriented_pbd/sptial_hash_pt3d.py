import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pytorch3d
from pytorch3d.ops import knn_points, ball_query
import math


class SpatialHash:
    def __init__(self, cell_size):
        self.cell_size = cell_size
        self.hash_map = {}

    def _hash(self, position):
        """Compute the hash key for the given 3D position(s)."""
        if len(position.shape) == 1:
            # [3]
            dict_key = (
                math.floor(position[0] / self.cell_size),
                math.floor(position[1] / self.cell_size),
                math.floor(position[2] / self.cell_size),
            )
            return dict_key

        elif len(position.shape) == 2:
            # [N, 3]
            index_0 = torch.floor(position[:, 0] / self.cell_size)
            index_1 = torch.floor(position[:, 1] / self.cell_size)
            index_2 = torch.floor(position[:, 2] / self.cell_size)

            dict_key_list = [
                (int(index_0[i], index_1[i], index_2[i]))
                for i in range(index_0.shape[0])
            ]
            return dict_key_list

        else:
            raise NotImplementedError

    def insert(self, particles):
        """Insert particles at the given position."""
        index = [x for x in range(particles.shape[0])]
        for i in range(particles.shape[0]):
            particle = particles[i]
            cell = self._hash(particle)
            if cell not in self.hash_map:
                self.hash_map[cell] = []
            self.hash_map[cell].append(i)

    def query(self, position):
        """Query all particles in the cell of the given position."""
        cell = self._hash(position)
        if isinstance(cell, tuple):
            return self.hash_map.get(cell, [])
        elif isinstance(cell, list):
            ret = []
            for cell_ in cell:
                ret.append(self.hash_map.get(cell_, []))
            return ret
        else:
            raise NotImplementedError

    def reset(self):
        """Reset the hash to be clean"""
        self.hash_map = {}


class SpatialHashPt3d(nn.Module):
    def __init__(self, cell_size=0.01, topk=10) -> None:
        super().__init__()
        self.cell_size = cell_size
        self.topk = topk
        self.points = None

    def insert(self, particles):
        self.points = particles.clone()

    def reset(self, particles):
        self.points = None
        self.points = particles.clone()

    def query(self, pts, override_topk=None):
        # pts: [N, 3]
        # self.points: [N, 3]
        # dists, indx, nnret = ball_query(
        #     pts.unsqueeze(0),
        #     self.points.unsqueeze(0),
        #     K=self.topk,
        #     radius=self.cell_size
        # )

        dists, indx, nnret = knn_points(
            pts.unsqueeze(0),
            self.points.unsqueeze(0),
            K=override_topk if override_topk is not None else self.topk,
        )

        dists = dists[0]  # [N, topk], padded with 0
        indx = indx[0]  # [N, topk], padded with -1

        return dists, indx, nnret


def build_spatial_hash(choice="dict", cell_size=0.01, topk=10):
    assert choice in ["dict", "pt3d", "faiss"]
    if choice == "dict":
        sh = SpatialHash(cell_size=cell_size)
    elif choice == "pt3d":
        sh = SpatialHashPt3d(cell_size=cell_size, topk=topk)
    else:
        raise NotImplementedError

    return sh
