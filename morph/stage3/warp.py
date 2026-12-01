"""Smooth inverse warp fields: Moving Least Squares (MLS) & Thin-Plate Splines (TPS).

Both compute inverse maps W^{-1}(x, y) -> (u, v) from target coordinates to source
coordinates on a coarse grid (default stride 6 px) and bilinearly upsample for
cv2.remap. This eliminates Delaunay triangle creases and keeps CPU runtime fast.
"""
from __future__ import annotations

import cv2
import numpy as np


def _sample_grid(H: int, W: int, grid_step: int) -> tuple[np.ndarray, np.ndarray]:
    gh = max(2, int(np.ceil(H / grid_step)) + 1)
    gw = max(2, int(np.ceil(W / grid_step)) + 1)
    xs = np.linspace(0.0, W - 1.0, gw, dtype=np.float64)
    ys = np.linspace(0.0, H - 1.0, gh, dtype=np.float64)
    return np.meshgrid(xs, ys)


def _upsample_map(
    gx: np.ndarray,
    gy: np.ndarray,
    out_h: int,
    out_w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Align-corners bilinear upsampling from coarse grid to (out_h, out_w)."""
    gh, gw = gx.shape
    ux = np.linspace(0.0, gw - 1.0, out_w, dtype=np.float32)
    uy = np.linspace(0.0, gh - 1.0, out_h, dtype=np.float32)
    mx_grid, my_grid = np.meshgrid(ux, uy)
    map_x = cv2.remap(gx.astype(np.float32), mx_grid, my_grid, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    map_y = cv2.remap(gy.astype(np.float32), mx_grid, my_grid, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return map_x, map_y


def mls_rigid_grid(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    out_shape: tuple[int, int],
    grid_step: int = 6,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Rigid Moving Least Squares inverse warp field (dst -> src).

    src_pts, dst_pts: [K, 2] float32 (x, y) control points.
    out_shape: (H, W) of target image.
    Returns (map_x, map_y) float32 of shape (H, W) for cv2.remap.
    """
    H, W = out_shape
    p = dst_pts.astype(np.float64)  # target space (query points live here)
    q = src_pts.astype(np.float64)  # source space (mapped output)
    K = len(p)

    grid_x, grid_y = _sample_grid(H, W, grid_step)
    v = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)  # [M, 2]
    M = len(v)

    if K == 0:
        return _upsample_map(grid_x, grid_y, H, W)
    if K == 1:
        shift = q[0] - p[0]
        return _upsample_map(grid_x + shift[0], grid_y + shift[1], H, W)

    # Weights w_i(v) = 1 / (||v - p_i||^2 + eps)^alpha
    diff = v[:, None, :] - p[None, :, :]  # [M, K, 2]
    dist2 = np.sum(diff * diff, axis=-1) + 1e-6  # [M, K]
    w = dist2 ** (-alpha)  # [M, K]
    w_sum = np.sum(w, axis=1, keepdims=True)  # [M, 1]

    p_star = (w @ p) / w_sum  # [M, 2]
    q_star = (w @ q) / w_sum  # [M, 2]

    p_hat = p[None, :, :] - p_star[:, None, :]  # [M, K, 2]
    q_hat = q[None, :, :] - q_star[:, None, :]  # [M, K, 2]

    # Similarity MLS (Schaefer et al. 2006 eq. 5): allows translation + rotation + uniform scale
    a = np.sum(w * (p_hat[..., 0] * q_hat[..., 0] + p_hat[..., 1] * q_hat[..., 1]), axis=1)
    b = np.sum(w * (p_hat[..., 0] * q_hat[..., 1] - p_hat[..., 1] * q_hat[..., 0]), axis=1)
    mu_s = np.sum(w * (p_hat[..., 0] ** 2 + p_hat[..., 1] ** 2), axis=1) + 1e-8
    cos_t = a / mu_s
    sin_t = b / mu_s

    vp = v - p_star  # [M, 2]
    rx = cos_t * vp[:, 0] - sin_t * vp[:, 1]
    ry = sin_t * vp[:, 0] + cos_t * vp[:, 1]
    out = q_star + np.stack([rx, ry], axis=-1)

    gh, gw = grid_x.shape
    return _upsample_map(out[:, 0].reshape(gh, gw), out[:, 1].reshape(gh, gw), H, W)


def tps_grid(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    out_shape: tuple[int, int],
    reg: float = 1e-3,
    grid_step: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Thin-Plate Spline inverse warp field (dst -> src)."""
    H, W = out_shape
    p = dst_pts.astype(np.float64)
    q = src_pts.astype(np.float64)
    K = len(p)

    grid_x, grid_y = _sample_grid(H, W, grid_step)
    if K < 3:
        return mls_rigid_grid(src_pts, dst_pts, out_shape, grid_step=grid_step)

    # Normalize coordinates for numerical stability
    scale = float(max(H, W, 1))
    pn = p / scale
    qn = q / scale

    diff = pn[:, None, :] - pn[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    U = np.where(r2 > 1e-12, r2 * np.log(np.maximum(r2, 1e-12)), 0.0)
    U += reg * np.eye(K)

    P = np.concatenate([np.ones((K, 1)), pn], axis=1)  # [K, 3]
    L = np.zeros((K + 3, K + 3), dtype=np.float64)
    L[:K, :K] = U
    L[:K, K:] = P
    L[K:, :K] = P.T

    rhs = np.zeros((K + 3, 2), dtype=np.float64)
    rhs[:K] = qn
    params = np.linalg.lstsq(L, rhs, rcond=None)[0]  # [K+3, 2]
    w_tps = params[:K]  # [K, 2]
    a_aff = params[K:]  # [3, 2]

    v = np.stack([grid_x.ravel() / scale, grid_y.ravel() / scale], axis=-1)  # [M, 2]
    dv = v[:, None, :] - pn[None, :, :]
    rv2 = np.sum(dv * dv, axis=-1)
    Uv = np.where(rv2 > 1e-12, rv2 * np.log(np.maximum(rv2, 1e-12)), 0.0)
    V_aff = np.concatenate([np.ones((len(v), 1)), v], axis=1)
    out = (Uv @ w_tps + V_aff @ a_aff) * scale

    gh, gw = grid_x.shape
    return _upsample_map(out[:, 0].reshape(gh, gw), out[:, 1].reshape(gh, gw), H, W)


def delaunay_warp_rgba(
    img_rgba: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    out_shape: tuple[int, int],
) -> np.ndarray:
    """Piecewise-linear Delaunay triangle affine warp (bounded to subject hull).

    Triangulates `dst_pts` (+ tight padded bbox corners around the subject) via
    cv2.Subdiv2D and warps each triangle from `src_pts` -> `dst_pts`.
    """
    H, W = out_shape
    src_h, src_w = img_rgba.shape[:2]
    s_pts = src_pts.astype(np.float32)
    d_pts = dst_pts.astype(np.float32)

    def _bbox_corners(pts: np.ndarray, max_w: int, max_h: int, pad_frac: float = 0.25) -> np.ndarray:
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        pw = max(20.0, (x1 - x0) * pad_frac)
        ph = max(20.0, (y1 - y0) * pad_frac)
        bx0, by0 = max(0.0, x0 - pw), max(0.0, y0 - ph)
        bx1, by1 = min(float(max_w - 1), x1 + pw), min(float(max_h - 1), y1 + ph)
        return np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float32)

    d_all = np.vstack([d_pts, _bbox_corners(d_pts, W, H)])
    s_all = np.vstack([s_pts, _bbox_corners(s_pts, src_w, src_h)])

    rect = (-10, -10, W + 20, H + 20)
    subdiv = cv2.Subdiv2D(rect)
    valid_pts = []
    for p in d_all:
        px = float(np.clip(p[0], -9.0, W + 8.0))
        py = float(np.clip(p[1], -9.0, H + 8.0))
        # Avoid exact duplicate points in Subdiv2D
        if valid_pts and np.min(np.sum((np.array(valid_pts) - [px, py]) ** 2, axis=1)) < 1.0:
            px += 0.5
            py += 0.5
        subdiv.insert((px, py))
        valid_pts.append((px, py))
    valid_arr = np.array(valid_pts, dtype=np.float32)

    def _find_idx(pt):
        d2 = np.sum((valid_arr - np.array(pt, dtype=np.float32)) ** 2, axis=1)
        return int(np.argmin(d2))

    out = np.zeros((H, W, 4), dtype=np.uint8)
    for tri in subdiv.getTriangleList():
        x1, y1, x2, y2, x3, y3 = tri
        i1, i2, i3 = _find_idx((x1, y1)), _find_idx((x2, y2)), _find_idx((x3, y3))
        if len({i1, i2, i3}) < 3:
            continue
        t_dst = np.array([d_all[i1], d_all[i2], d_all[i3]], dtype=np.float32)
        t_src = np.array([s_all[i1], s_all[i2], s_all[i3]], dtype=np.float32)

        r_dst = cv2.boundingRect(t_dst)
        r_src = cv2.boundingRect(t_src)
        if r_dst[2] <= 0 or r_dst[3] <= 0 or r_src[2] <= 0 or r_src[3] <= 0:
            continue
        dx0, dy0, dw, dh = r_dst
        sx0, sy0, sw, sh = r_src
        if dx0 + dw <= 0 or dy0 + dh <= 0 or dx0 >= W or dy0 >= H:
            continue
        if sx0 + sw <= 0 or sy0 + sh <= 0 or sx0 >= src_w or sy0 >= src_h:
            continue

        dx1, dy1 = min(W, dx0 + dw), min(H, dy0 + dh)
        dx0c, dy0c = max(0, dx0), max(0, dy0)
        sx1, sy1 = min(src_w, sx0 + sw), min(src_h, sy0 + sh)
        sx0c, sy0c = max(0, sx0), max(0, sy0)
        if dx1 <= dx0c or dy1 <= dy0c or sx1 <= sx0c or sy1 <= sy0c:
            continue

        t_src_off = t_src - np.array([sx0c, sy0c], dtype=np.float32)
        t_dst_off = t_dst - np.array([dx0c, dy0c], dtype=np.float32)
        patch = img_rgba[sy0c:sy1, sx0c:sx1]
        M = cv2.getAffineTransform(t_src_off, t_dst_off)
        warped_patch = cv2.warpAffine(
            patch, M, (dx1 - dx0c, dy1 - dy0c),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )
        mask = np.zeros((dy1 - dy0c, dx1 - dx0c), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.int32(np.round(t_dst_off)), 255)
        roi = out[dy0c:dy1, dx0c:dx1]
        m_bool = mask > 0
        roi[m_bool] = warped_patch[m_bool]
    return out


def warp_rgba(
    img_rgba: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    out_shape: tuple[int, int],
    method: str = "mls",
    grid_step: int = 6,
) -> np.ndarray:
    """Inverse-warp an RGBA uint8 image from `src_pts` pose to `dst_pts` pose."""
    if method == "delaunay":
        return delaunay_warp_rgba(img_rgba, src_pts, dst_pts, out_shape)
    if method == "mls":
        mx, my = mls_rigid_grid(src_pts, dst_pts, out_shape, grid_step=grid_step)
    elif method == "tps":
        mx, my = tps_grid(src_pts, dst_pts, out_shape, grid_step=grid_step)
    else:
        raise ValueError(f"Unknown warp method: {method}")

    return cv2.remap(
        img_rgba,
        mx,
        my,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def warp_field_jacobian_det(map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Compute finite-difference Jacobian determinant of a 2D warp field."""
    dy_x, dx_x = np.gradient(map_x.astype(np.float32))
    dy_y, dx_y = np.gradient(map_y.astype(np.float32))
    return dx_x * dy_y - dy_x * dx_y
