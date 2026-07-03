"""Render a solid 3D F3 cube (all 6 faces, per-face gain) as a title image.
-> presentation/figs/f3_cover.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
cube = np.load(os.path.join(ROOT, "f3_cube.npy"))     # (inline, crossline, time)
sub = cube[120:520, 230:730, 60:462]                  # interior + drop weak shallow part
s = 1
sub = sub[::s, ::s, ::s]                               # uniform downsample (keeps proportions)
D, H, W = sub.shape
cmap = plt.get_cmap("seismic")


def cols(f):                                           # per-face gain -> every face vivid
    A = float(np.percentile(np.abs(f), 99)) or 1.0
    return cmap(Normalize(-A, A)(f))


fig = plt.figure(figsize=(11, 10))
ax = fig.add_subplot(111, projection="3d")
di, hi, wi = np.arange(D + 1), np.arange(H + 1), np.arange(W + 1)


def surf(X, Y, Z, f):
    ax.plot_surface(X, Y, Z, facecolors=cols(f), rstride=1, cstride=1, shade=False, antialiased=False)


X, Y = np.meshgrid(di, hi, indexing="ij")             # time faces (inline x crossline)
surf(X, Y, np.zeros_like(X, float), sub[:, :, 0])
surf(X, Y, np.full_like(X, W, float), sub[:, :, W - 1])
X, Z = np.meshgrid(di, wi, indexing="ij")             # crossline faces (inline x time)
surf(X, np.zeros_like(X, float), Z, sub[:, 0, :])
surf(X, np.full_like(X, H, float), Z, sub[:, H - 1, :])
Y, Z = np.meshgrid(hi, wi, indexing="ij")             # inline faces (crossline x time)
surf(np.zeros_like(Y, float), Y, Z, sub[0, :, :])
surf(np.full_like(Y, D, float), Y, Z, sub[D - 1, :, :])

ax.set_zlim(W, 0)
ax.set_box_aspect((D, H, W))
ax.view_init(elev=22, azim=-55)
ax.set_axis_off()
out = os.path.join(ROOT, "presentation", "figs", "f3_cover.png")
fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0)
print("saved", out)
