import time

import mujoco.viewer
import mujoco
import numpy as np
from legged_gym import LEGGED_GYM_ROOT_DIR
import torch
import yaml
from scipy.spatial.transform import Rotation as R
from typing import Optional, Union, List, Sequence, Tuple
import os

def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply two quaternions together.

    Args:
        q1: The first quaternion in (w, x, y, z). Shape is (..., 4).
        q2: The second quaternion in (w, x, y, z). Shape is (..., 4).

    Returns:
        The product of the two quaternions in (w, x, y, z). Shape is (..., 4).

    Raises:
        ValueError: Input shapes of ``q1`` and ``q2`` are not matching.
    """
    # check input is correct
    if q1.shape != q2.shape:
        msg = f"Expected input quaternion shape mismatch: {q1.shape} != {q2.shape}."
        raise ValueError(msg)
    # reshape to (N, 4) for multiplication
    shape = q1.shape
    q1 = q1.reshape(-1, 4)
    q2 = q2.reshape(-1, 4)
    # extract components from quaternions
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    # perform multiplication
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)

    return torch.stack([w, x, y, z], dim=-1).view(shape)

def quat_conjugate(a):
    shape = a.shape
    a = a.reshape(-1, 4)
    return torch.cat((-a[:, :3], a[:, -1:]), dim=-1).view(shape)

def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    """Computes the conjugate of a quaternion.

    Args:
        q: The quaternion orientation in (w, x, y, z). Shape is (..., 4).

    Returns:
        The conjugate quaternion in (w, x, y, z). Shape is (..., 4).
    """
    shape = q.shape
    q = q.reshape(-1, 4)
    return torch.cat((q[..., 0:1], -q[..., 1:]), dim=-1).view(shape)

def quat_inv(q: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Computes the inverse of a quaternion.

    Args:
        q: The quaternion orientation in (w, x, y, z). Shape is (N, 4).
        eps: A small value to avoid division by zero. Defaults to 1e-9.

    Returns:
        The inverse quaternion in (w, x, y, z). Shape is (N, 4).
    """
    return quat_conjugate(q) / q.pow(2).sum(dim=-1, keepdim=True).clamp(min=eps)

def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Apply a quaternion rotation to a vector.

    Args:
        quat: The quaternion in (w, x, y, z). Shape is (..., 4).
        vec: The vector in (x, y, z). Shape is (..., 3).

    Returns:
        The rotated vector in (x, y, z). Shape is (..., 3).
    """
    # store shape
    shape = vec.shape
    # reshape to (N, 3) for multiplication
    quat = quat.reshape(-1, 4)
    vec = vec.reshape(-1, 3)
    # extract components from quaternions
    xyz = quat[:, 1:]
    t = xyz.cross(vec, dim=-1) * 2
    return (vec + quat[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)

def quat_slerp(q1: torch.Tensor, q2: torch.Tensor, tau: float) -> torch.Tensor:
    """Performs spherical linear interpolation (SLERP) between two quaternions.

    This function does not support batch processing.

    Args:
        q1: First quaternion in (w, x, y, z) format.
        q2: Second quaternion in (w, x, y, z) format.
        tau: Interpolation coefficient between 0 (q1) and 1 (q2).

    Returns:
        Interpolated quaternion in (w, x, y, z) format.
    """
    assert isinstance(q1, torch.Tensor), "Input must be a torch tensor"
    assert isinstance(q2, torch.Tensor), "Input must be a torch tensor"
    if tau == 0.0:
        return q1
    elif tau == 1.0:
        return q2
    d = torch.dot(q1, q2)
    if abs(abs(d) - 1.0) < torch.finfo(q1.dtype).eps * 4.0:
        return q1
    if d < 0.0:
        # Invert rotation
        d = -d
        q2 *= -1.0
    angle = torch.acos(torch.clamp(d, -1, 1))
    if abs(angle) < torch.finfo(q1.dtype).eps * 4.0:
        return q1
    isin = 1.0 / torch.sin(angle)
    q1 = q1 * torch.sin((1.0 - tau) * angle) * isin
    q2 = q2 * torch.sin(tau * angle) * isin
    q1 = q1 + q2
    return q1

def matrix_from_quat(quaternions: torch.Tensor) -> torch.Tensor:
    """Convert rotations given as quaternions to rotation matrices.

    Args:
        quaternions: The quaternion orientation in (w, x, y, z). Shape is (..., 4).

    Returns:
        Rotation matrices. The shape is (..., 3, 3).

    Reference:
        https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/transforms/rotation_conversions.py#L41-L70
    """
    r, i, j, k = torch.unbind(quaternions, -1)
    # pyre-fixme[58]: `/` is not supported for operand types `float` and `Tensor`.
    two_s = 2.0 / (quaternions * quaternions).sum(-1)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def subtract_frame_transforms(
    t01: torch.Tensor, q01: torch.Tensor, t02: Optional[torch.Tensor] = None, q02: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Subtract transformations between two reference frames into a stationary frame.

    It performs the following transformation operation: :math:`T_{12} = T_{01}^{-1} \times T_{02}`,
    where :math:`T_{AB}` is the homogeneous transformation matrix from frame A to B.

    Args:
        t01: Position of frame 1 w.r.t. frame 0. Shape is (N, 3).
        q01: Quaternion orientation of frame 1 w.r.t. frame 0 in (w, x, y, z). Shape is (N, 4).
        t02: Position of frame 2 w.r.t. frame 0. Shape is (N, 3).
            Defaults to None, in which case the position is assumed to be zero.
        q02: Quaternion orientation of frame 2 w.r.t. frame 0 in (w, x, y, z). Shape is (N, 4).
            Defaults to None, in which case the orientation is assumed to be identity.

    Returns:
        A tuple containing the position and orientation of frame 2 w.r.t. frame 1.
        Shape of the tensors are (N, 3) and (N, 4) respectively.
    """
    # compute orientation
    q10 = quat_inv(q01)
    if q02 is not None:
        q12 = quat_mul(q10, q02)
    else:
        q12 = q10
    # compute translation
    if t02 is not None:
        t12 = quat_apply(q10, t02 - t01)
    else:
        t12 = quat_apply(q10, -t01)
    return t12, q12


def copysign(mag: float, other: torch.Tensor) -> torch.Tensor:
    """Create a new floating-point tensor with the magnitude of input and the sign of other, element-wise.

    Note:
        The implementation follows from `torch.copysign`. The function allows a scalar magnitude.

    Args:
        mag: The magnitude scalar.
        other: The tensor containing values whose signbits are applied to magnitude.

    Returns:
        The output tensor.
    """
    mag_torch = abs(mag) * torch.ones_like(other)
    return torch.copysign(mag_torch, other)

def euler_xyz_from_quat(
    quat: torch.Tensor, wrap_to_2pi: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert rotations given as quaternions to Euler angles in radians.

    Note:
        The euler angles are assumed in XYZ extrinsic convention.

    Args:
        quat: The quaternion orientation in (w, x, y, z). Shape is (N, 4).
        wrap_to_2pi (bool): Whether to wrap output Euler angles into [0, 2π). If
            False, angles are returned in the default range (−π, π]. Defaults to
            False.

    Returns:
        A tuple containing roll-pitch-yaw. Each element is a tensor of shape (N,).

    Reference:
        https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
    """
    q_w, q_x, q_y, q_z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    # roll (x-axis rotation)
    sin_roll = 2.0 * (q_w * q_x + q_y * q_z)
    cos_roll = 1 - 2 * (q_x * q_x + q_y * q_y)
    roll = torch.atan2(sin_roll, cos_roll)

    # pitch (y-axis rotation)
    sin_pitch = 2.0 * (q_w * q_y - q_z * q_x)
    pitch = torch.where(torch.abs(sin_pitch) >= 1, copysign(torch.pi / 2.0, sin_pitch), torch.asin(sin_pitch))

    # yaw (z-axis rotation)
    sin_yaw = 2.0 * (q_w * q_z + q_x * q_y)
    cos_yaw = 1 - 2 * (q_y * q_y + q_z * q_z)
    yaw = torch.atan2(sin_yaw, cos_yaw)

    if wrap_to_2pi:
        return roll % (2 * torch.pi), pitch % (2 * torch.pi), yaw % (2 * torch.pi)
    return roll, pitch, yaw

def _uniform_noise(x: torch.Tensor, n_min: float, n_max: float, in_device: Union[torch.device, str] = "cpu") -> torch.Tensor:
    return x + torch.empty_like(x, device=in_device).uniform_(float(n_min), float(n_max))

def _apply_field_noise(x: torch.Tensor, key: str, device: Union[torch.device, str] = "cpu") -> torch.Tensor:
    state_noise ={
        "base_lin_vel": {"n_min": -0.3, "n_max": 0.3},
        "base_ang_vel": {"n_min": -0.2, "n_max": 0.2},
        "joint_pos":    {"n_min": -0.01, "n_max": 0.01},
        "joint_vel":    {"n_min": -0.3, "n_max": 0.3},
    }
    cfg = state_noise.get(key)
    if cfg is None:
        return x
    return _uniform_noise(x, cfg["n_min"], cfg["n_max"], device)

def wrap_to_pi(angles: torch.Tensor) -> torch.Tensor:
    r"""Wraps input angles (in radians) to the range :math:`[-\pi, \pi]`.

    This function wraps angles in radians to the range :math:`[-\pi, \pi]`, such that
    :math:`\pi` maps to :math:`\pi`, and :math:`-\pi` maps to :math:`-\pi`. In general,
    odd positive multiples of :math:`\pi` are mapped to :math:`\pi`, and odd negative
    multiples of :math:`\pi` are mapped to :math:`-\pi`.

    The function behaves similar to MATLAB's `wrapToPi <https://www.mathworks.com/help/map/ref/wraptopi.html>`_
    function.

    Args:
        angles: Input angles of any shape.

    Returns:
        Angles in the range :math:`[-\pi, \pi]`.
    """
    # wrap to [0, 2*pi)
    wrapped_angle = (angles + torch.pi) % (2 * torch.pi)
    # map to [-pi, pi]
    # we check for zero in wrapped angle to make it go to pi when input angle is odd multiple of pi
    return torch.where((wrapped_angle == 0) & (angles > 0), torch.pi, wrapped_angle - torch.pi)

def quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Apply an inverse quaternion rotation to a vector.

    Args:
        quat: The quaternion in (w, x, y, z). Shape is (..., 4).
        vec: The vector in (x, y, z). Shape is (..., 3).

    Returns:
        The rotated vector in (x, y, z). Shape is (..., 3).
    """
    # store shape
    shape = vec.shape
    # reshape to (N, 3) for multiplication
    quat = quat.reshape(-1, 4)
    vec = vec.reshape(-1, 3)
    # extract components from quaternions
    xyz = quat[:, 1:]
    t = xyz.cross(vec, dim=-1) * 2
    return (vec - quat[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)







class MultiMotionLoader:
    """
    Efficient motion bank:
      - Concatenates all clips along time with per-clip offsets/lengths.
      - Exposes batched getters via (motion_ids, time_steps).
      - Computes per-clip stride from sim_hz for index mapping.

    Assumptions:
      * All motions share the SAME joint and body order (as in your current pipeline).
      * Each .npz contains: 'fps', 'joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w',
        'body_lin_vel_w', 'body_ang_vel_w'.
    """

    def __init__(
        self,
        motion_files: Sequence[str],
        body_indexes: Sequence[int],
        sim_hz: float,                    # 1 / (env.cfg.decimation * env.cfg.sim.dt)
        device: Union[torch.device, str] = "cpu",
        use_mmap: bool = True,           # memory-map large npz for low RAM usage
        fix_yaw_offsets: Optional[Sequence[float]] = None,

        robot_default_joint_pos: Optional[torch.Tensor] = None,
        robot_default_joint_vel: Optional[torch.Tensor] = None,
        robot_default_root_pos: Optional[torch.Tensor] = None,
        robot_default_root_rot: Optional[torch.Tensor] = None,
        robot_default_body_pos: Optional[torch.Tensor] = None,
        robot_default_body_quat: Optional[torch.Tensor] = None,
    ):
        self.device = torch.device(device)
        self.body_indexes = torch.as_tensor(body_indexes, device=self.device, dtype=torch.long)
        fps_list: List[float] = []
        lengths: List[int] = []
        # Collect tensors per field then cat at the end
        Jpos, Jvel = [], []
        Bpos, Bquat, Blin, Bang = [], [], [], []

        offsets = []
        cur_off = 0

        self.def_jp = robot_default_joint_pos
        self.def_jv = robot_default_joint_vel
        self.def_rp = robot_default_root_pos
        self.def_rr = robot_default_root_rot
        self.def_bp = robot_default_body_pos
        self.def_bq = robot_default_body_quat

        # print("show default robot jp:", self.def_jp)
        # show default robot jp: tensor([-0.3120, -0.3120,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
        #  0.0000,  0.6690,  0.6690,  0.2000,  0.2000, -0.3630, -0.3630,  0.2000,
        # -0.2000,  0.0000,  0.0000,  0.0000,  0.0000,  0.6000,  0.6000,  0.0000,
        #  0.0000,  0.0000,  0.0000,  0.0000,  0.0000], device='cuda:0')
        # exit(0)





        # If no offsets provided, assume 0.0 for all
        if fix_yaw_offsets is None:
            fix_yaw_offsets = [0.0] * len(motion_files)

        assert len(fix_yaw_offsets) == len(motion_files), "Offsets length must match motion_files length"

        # print("show motion_files:", motion_files)
        for i, f in enumerate(motion_files):
            assert os.path.isfile(f), f"Invalid file path: {f}"
            data = np.load(f, mmap_mode="r" if use_mmap else None) # ,allow_pickle=True

            fps = float(data["fps"])
            print("#######")
            print(fps)
            fps_list.append(fps)

            # Convert to torch on the target device (no copy if already contiguous & CPU->GPU copy once)
            jp = torch.tensor(data["joint_pos"], dtype=torch.float32)
            jv = torch.tensor(data["joint_vel"], dtype=torch.float32)
            bp = torch.tensor(data["body_pos_w"], dtype=torch.float32)
            bq = torch.tensor(data["body_quat_w"], dtype=torch.float32)
            bl = torch.tensor(data["body_lin_vel_w"], dtype=torch.float32)
            ba = torch.tensor(data["body_ang_vel_w"], dtype=torch.float32)


            # select body subset with preserved order
            bp = bp[:, self.body_indexes.cpu()]   # (T, B, 3)
            bq = bq[:, self.body_indexes.cpu()]   # (T, B, 4)

            # bq = bq[:,:, [3,0,1,2]]  # convert from (x,y,z,w) to (w,x,y,z) for quat operations
            
            bl = bl[:, self.body_indexes.cpu()]   # (T, B, 3)
            ba = ba[:, self.body_indexes.cpu()]   # (T, B, 3)

            # print("shape of bp before yaw fix:", bp.shape)  # shape of bp before yaw fix: torch.Size([1000, 15, 3])
            # print("shape of bq before yaw fix:", bq.shape)  # shape of bq before yaw fix: torch.Size([1000, 15, 4])
            # print("shape of bl before yaw fix:", bl.shape)  # shape of bl before yaw fix: torch.Size([1000, 15, 3])
            # print("shape of ba before yaw fix:", ba.shape)  # shape of ba before yaw fix: torch.Size([1000, 15, 3])
            # --- CONDITIONAL ROTATION LOGIC ---
            yaw_fix = fix_yaw_offsets[i]

            

            if abs(yaw_fix) > 0.001 and self.def_jp is not None:
                print(f"Motion {i}: Generating Safe-Start Warmup (5 frames)...")
                num_warmup = 30

                # 1. 关节 & 速度
                start_jp = self.def_jp.clone().to(jp.device)
                start_jv = torch.zeros_like(jv[0])
                start_bl = torch.zeros_like(bl[0])
                start_ba = torch.zeros_like(ba[0])

                # 2. 计算目标变换
                motion_root_p = bp[0, 0]
                target_root_p = motion_root_p.clone()
                target_root_p[2] = self.def_rp[2] if self.def_rp is not None else 0.78

                motion_root_q = bq[0, 0]
                w, x, y, z = motion_root_q[0], motion_root_q[1], motion_root_q[2], motion_root_q[3]
                yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
                
                half_yaw = yaw * 0.5
                cy = torch.cos(half_yaw)
                sy = torch.sin(half_yaw)
                target_root_q = torch.stack([cy, torch.zeros_like(cy), torch.zeros_like(cy), sy])

                # 3. 刚体变换
                if self.def_bp is not None and self.def_bq is not None:
                    # ✅ 关键修正：先筛选出需要的 body，再进行刚体变换
                    curr_bps = self.def_bp.clone().to(bp.device)
                    curr_bqs = self.def_bq.clone().to(bq.device)
                    
                    # ✅ 应用 body_indexes 筛选（和 motion 数据保持一致）
                    curr_bps = curr_bps[self.body_indexes.cpu()]  # (B_selected, 3)
                    curr_bqs = curr_bqs[self.body_indexes.cpu()]  # (B_selected, 4)
                    
                    # A. 旋转变换
                    def_root_q = curr_bqs[0]  # 现在 index 0 是筛选后的 root
                    q_delta = quat_mul(
                        target_root_q.unsqueeze(0), 
                        quat_conjugate(def_root_q.unsqueeze(0))
                    )
                    
                    start_bq = quat_mul(q_delta.repeat(curr_bqs.shape[0], 1), curr_bqs)

                    # B. 位置变换
                    rel_pos = curr_bps - curr_bps[0]
                    rot_rel_pos = quat_apply(q_delta.repeat(curr_bps.shape[0], 1), rel_pos)
                    start_bp = target_root_p + rot_rel_pos

                else:
                    # Fallback
                    start_bq = bq[0].clone()
                    q_delta = quat_mul(
                        target_root_q.unsqueeze(0), 
                        quat_conjugate(motion_root_q.unsqueeze(0))
                    )
                    start_bq = quat_mul(q_delta.repeat(start_bq.shape[0], 1), start_bq)
                    
                    start_bp = bp[0].clone()
                    rel_pos = start_bp - start_bp[0]
                    rot_rel_pos = quat_apply(q_delta.repeat(start_bp.shape[0], 1), rel_pos)
                    start_bp = target_root_p + rot_rel_pos

                # === 2. 生成插值帧 ===
                alphas = torch.linspace(0, 1, num_warmup + 1, device=jp.device)[:-1]

                warmup_jp, warmup_jv = [], []
                warmup_bp, warmup_bq = [], []
                warmup_bl, warmup_ba = [], []
                
                end_jp, end_jv = jp[0], jv[0]
                end_bp, end_bq = bp[0], bq[0]
                end_bl, end_ba = bl[0], ba[0]

                for alpha in alphas:
                    warmup_jp.append(torch.lerp(start_jp, end_jp, alpha))
                    warmup_jv.append(torch.lerp(start_jv, end_jv, alpha))
                    warmup_bp.append(torch.lerp(start_bp, end_bp, alpha))
                    warmup_bl.append(torch.lerp(start_bl, end_bl, alpha))
                    warmup_ba.append(torch.lerp(start_ba, end_ba, alpha))

                    curr_bq_frame = torch.zeros_like(end_bq)
                    for b_idx in range(end_bq.shape[0]):
                        curr_bq_frame[b_idx] = quat_slerp(start_bq[b_idx], end_bq[b_idx], alpha)
                    warmup_bq.append(curr_bq_frame)

                # === 3. 拼接 ===
                jp = torch.cat([torch.stack(warmup_jp), jp], dim=0)
                jv = torch.cat([torch.stack(warmup_jv), jv], dim=0)
                bp = torch.cat([torch.stack(warmup_bp), bp], dim=0)
                bq = torch.cat([torch.stack(warmup_bq), bq], dim=0)
                bl = torch.cat([torch.stack(warmup_bl), bl], dim=0)
                ba = torch.cat([torch.stack(warmup_ba), ba], dim=0)


            lift_height = 0.1 # lift the first frame's pelvis by 0.10m
            bp[:, 0, 2] += lift_height


            T = jp.shape[0]
            lengths.append(T)
            offsets.append(cur_off)
            cur_off += T

            Jpos.append(jp)
            Jvel.append(jv)
            Bpos.append(bp)
            Bquat.append(bq)
            Blin.append(bl)
            Bang.append(ba)


        # import ipdb; ipdb.set_trace()
        # Concatenate along time (dim 0), then move to device
        self.joint_pos      = torch.cat(Jpos, dim=0).to(self.device)        # (sumT, J)
        self.joint_vel      = torch.cat(Jvel, dim=0).to(self.device)        # (sumT, J)
        self.body_pos_w     = torch.cat(Bpos, dim=0).to(self.device)        # (sumT, B, 3)
        self.body_quat_w    = torch.cat(Bquat, dim=0).to(self.device)       # (sumT, B, 4)

        self.body_lin_vel_w = torch.cat(Blin, dim=0).to(self.device)        # (sumT, B, 3)
        self.body_ang_vel_w = torch.cat(Bang, dim=0).to(self.device)        # (sumT, B, 3)

        self.offsets = torch.as_tensor(offsets, device=self.device, dtype=torch.long)  # (M,)
        self.lengths = torch.as_tensor(lengths, device=self.device, dtype=torch.long)  # (M,)
        self.fps     = torch.as_tensor(fps_list, device=self.device, dtype=torch.float32)  # (M,)

        # Map sim steps to motion frames: nearest neighbor stride per clip
        # sim_hz = 1 / (env.cfg.decimation * env.cfg.sim.dt)
        self.sim_hz  = float(sim_hz)
        self.stride  = torch.clamp((self.sim_hz/self.fps).round().to(torch.long), min=1)  # (M,)
        # show value of self.sim_hz: 50.0
        # show value of self.fps: tensor([50., 50., 50.], device='cuda:0')
        # show value of self.stride: tensor([1, 1, 1], device='cuda:0')
        # Derived: number of bins per motion for adaptive sampling
        # A "bin" spans the whole motion time; we’ll reuse your existing binning formula per motion.
        # self.bin_count = torch.ceil(self.lengths / self.stride).to(torch.long) + 1  # (M,)
        motion_duration_in_steps = torch.ceil(self.lengths.float() / self.stride)
        self.bin_count = torch.ceil(motion_duration_in_steps / self.sim_hz).to(torch.long) + 1
        # print("show self.bin_count:", self.bin_count) # tensor([8411, 6575, 6575], device='cuda:0')
        

    @property
    def num_motions(self) -> int:
        return self.offsets.shape[0]
    
    def get_lengths(self, motion_id):
        return self.lengths[motion_id]
    


    def _compute_angular_velocity(self, q_next, q_curr, dt):
        """
        Computes angular velocity from two sets of quaternions.
        Formula: 2 * log(q_next * q_curr^-1) / dt
        """
        # Isaac Lab utils should be imported: quat_mul, quat_inv
        q_diff = quat_mul(q_next, quat_inv(q_curr))
        
        # Standardize quaternion (w > 0) to ensure shortest path
        flip_mask = q_diff[..., 0] < 0
        q_diff[flip_mask] *= -1.0

        w = q_diff[..., 0]
        vec = q_diff[..., 1:]
        
        # Angle = 2 * atan2(norm(vec), w)
        sin_theta_over_2 = torch.norm(vec, p=2, dim=-1)
        angle = 2.0 * torch.atan2(sin_theta_over_2, w)
        
        # Axis = vec / sin_theta_over_2
        # Handle small angles to avoid division by zero
        small_angle = sin_theta_over_2 < 1e-6
        scale = torch.zeros_like(sin_theta_over_2)
        
        scale[~small_angle] = angle[~small_angle] / (sin_theta_over_2[~small_angle] * dt)
        scale[small_angle] = 2.0 / dt # Small angle approximation

        return vec * scale.unsqueeze(-1)

    def _to_global_index(self, motion_ids: torch.Tensor, time_steps: torch.Tensor) -> torch.Tensor:
        """
        Map (motion_id, time_step) to global time index in concatenated tensors.
        time_steps are in *sim steps*; we convert to motion frame index with per-motion stride.
        """
        # frame_idx = clamp( time_steps * stride[motion] , [0, lengths[motion]-1] )
        stride = self.stride[motion_ids]              # (N,)
        lengths = self.lengths[motion_ids]            # (N,)
        offsets = self.offsets[motion_ids]            # (N,)

        # frame_idx = (time_steps // stride).clamp(min=0, max=lengths - 1)
        frame_idx = time_steps // stride                      # (N,)
        frame_idx = torch.clamp(frame_idx, min=0)            # scalar lower bound OK
        frame_idx = torch.minimum(frame_idx, lengths - 1)    # elementwise upper bound



        return offsets + frame_idx
    
    # ---- Batched getters ----------------------------------------------------
    def get_joint_pos(self, motion_ids: torch.Tensor, time_steps: torch.Tensor) -> torch.Tensor:
        idx = self._to_global_index(motion_ids, time_steps)
        return self.joint_pos.index_select(0, idx)

    def get_joint_vel(self, motion_ids: torch.Tensor, time_steps: torch.Tensor) -> torch.Tensor:
        idx = self._to_global_index(motion_ids, time_steps)
        return self.joint_vel.index_select(0, idx)

    def get_body_pos_w(self, motion_ids: torch.Tensor, time_steps: torch.Tensor) -> torch.Tensor:
        idx = self._to_global_index(motion_ids, time_steps)
        return self.body_pos_w.index_select(0, idx)

    def get_body_quat_w(self, motion_ids: torch.Tensor, time_steps: torch.Tensor) -> torch.Tensor:
        idx = self._to_global_index(motion_ids, time_steps)
        return self.body_quat_w.index_select(0, idx)

    def get_body_lin_vel_w(self, motion_ids: torch.Tensor, time_steps: torch.Tensor) -> torch.Tensor:
        idx = self._to_global_index(motion_ids, time_steps)
        return self.body_lin_vel_w.index_select(0, idx)

    def get_body_ang_vel_w(self, motion_ids: torch.Tensor, time_steps: torch.Tensor) -> torch.Tensor:
        idx = self._to_global_index(motion_ids, time_steps)
        return self.body_ang_vel_w.index_select(0, idx)


def forge_fake_height_scan(real_pos, real_quat, local_offsets, device):
    if isinstance(real_quat, np.ndarray):
        real_quat = torch.from_numpy(real_quat).to(device)
    if isinstance(real_pos, np.ndarray):
        real_pos = torch.from_numpy(real_pos).to(device)
    
    pos = real_pos.squeeze(0)
    quat = real_quat.squeeze(0)
    w, x, y, z = quat[0], quat[1], quat[2], quat[3]

    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = torch.atan2(siny_cosp, cosy_cosp)

    cos_theta = torch.cos(yaw)
    sin_theta = torch.sin(yaw)

    lx = local_offsets[:, 0]
    ly = local_offsets[:, 1]

    rotated_x = lx * cos_theta - ly * sin_theta
    rotated_y = lx * sin_theta + ly * cos_theta

    world_x = rotated_x + pos[0]
    world_y = rotated_y + pos[1]

    world_z = torch.zeros_like(world_x)

    fake_hits = torch.stack([world_x, world_y, world_z], dim=1)

    fake_hits = fake_hits.unsqueeze(0)

    fake_mask = torch.zeros((1, 187), dtype=torch.bool, device=device)

    return fake_hits, fake_mask



def get_gravity_orientation(quaternion):
    qw = quaternion[0]
    qx = quaternion[1]
    qy = quaternion[2]
    qz = quaternion[3]

    gravity_orientation = np.zeros(3)

    gravity_orientation[0] = 2 * (-qz * qx + qw * qy)
    gravity_orientation[1] = -2 * (qz * qy + qw * qx)
    gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)

    return gravity_orientation


def pd_control(target_q, q, kp, target_dq, dq, kd):
    """Calculates torques from position commands"""
    return (target_q - q) * kp + (target_dq - dq) * kd


if __name__ == "__main__":
    # get config file name from command line
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("config_file", type=str, help="config file name in the config folder")
    args = parser.parse_args()
    config_file = args.config_file
    with open(f"{LEGGED_GYM_ROOT_DIR}/deploy/deploy_mujoco/configs/{config_file}", "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        policy_path = config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
        xml_path = config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)

        simulation_duration = config["simulation_duration"]
        simulation_dt = config["simulation_dt"]
        control_decimation = config["control_decimation"]

        kps = np.array(config["kps"], dtype=np.float32)
        kds = np.array(config["kds"], dtype=np.float32)
        effort_limits = np.array(config["effort_limit"], dtype=np.float32)

        default_angles_action_sequence = np.array(config["default_angles"], dtype=np.float32)

        ang_vel_scale = config["ang_vel_scale"]
        dof_pos_scale = config["dof_pos_scale"]
        dof_vel_scale = config["dof_vel_scale"]
        action_scale_action_sequence = config["action_scale"]
        cmd_scale = np.array(config["cmd_scale"], dtype=np.float32)

        num_actions = config["num_actions"]
        num_obs = config["num_obs"]
        
        cmd = np.array(config["cmd_init"], dtype=np.float32)

    policy_group_names = [
                    # --- Group 1: Legs (hips then knees) ---
                    "left_hip_pitch_joint", "right_hip_pitch_joint", 
                    "left_hip_roll_joint", "right_hip_roll_joint", 
                    "left_hip_yaw_joint", "right_hip_yaw_joint", 
                    "left_knee_joint", "right_knee_joint", 
                    # --- Group 2: Waist --- 
                    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", 
                    # --- Group 3: Arms (shoulders then elbows) --- 
                    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", 
                    "left_shoulder_roll_joint", "right_shoulder_roll_joint", 
                    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
                    "left_elbow_joint", "right_elbow_joint",
                    # --- Group 4: Ankle --- 
                    "left_ankle_pitch_joint", "right_ankle_pitch_joint", 
                    "left_ankle_roll_joint", "right_ankle_roll_joint", 
                    # --- Group 5: Wrist --- 
                    "left_wrist_roll_joint", "right_wrist_roll_joint", 
                    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
                    "left_wrist_yaw_joint", "right_wrist_yaw_joint"]
                
    deployment_joint_names = [
                    'left_hip_pitch_joint', 'right_hip_pitch_joint', 'waist_yaw_joint', 'left_hip_roll_joint',
                    'right_hip_roll_joint', 'waist_roll_joint', 'left_hip_yaw_joint', 'right_hip_yaw_joint', 
                    'waist_pitch_joint', 'left_knee_joint', 'right_knee_joint', 'left_shoulder_pitch_joint', 
                    'right_shoulder_pitch_joint', 'left_ankle_pitch_joint', 'right_ankle_pitch_joint', 
                    'left_shoulder_roll_joint', 'right_shoulder_roll_joint', 'left_ankle_roll_joint', 
                    'right_ankle_roll_joint', 'left_shoulder_yaw_joint', 'right_shoulder_yaw_joint', 
                    'left_elbow_joint', 'right_elbow_joint', 'left_wrist_roll_joint', 'right_wrist_roll_joint', 
                    'left_wrist_pitch_joint', 'right_wrist_pitch_joint', 'left_wrist_yaw_joint', 'right_wrist_yaw_joint']
                
                
    isaaclab2actionsequence_idx = [policy_group_names.index(name) for name in deployment_joint_names]
    isaaclab2actionsequence_idx = torch.tensor(isaaclab2actionsequence_idx, dtype=torch.long, device='cpu')


    # define context variables
    action = np.zeros(num_actions, dtype=np.float32)
    #target_dof_pos_isaaclab = default_angles_action_sequence[action_reorder_idx]
    target_dof_pos_isaaclab = default_angles_action_sequence
    obs = np.zeros(num_obs, dtype=np.float32)

    counter = 0

    # Load robot model
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    m.opt.timestep = simulation_dt


    # ---------------------------------------------------------------------------    
    # 初始化 Motion Loader (针对单个文件)
    # ---------------------------------------------------------------------------
    #default_angles_isaaclab = default_angles_action_sequence[action_reorder_idx]
    default_angles_isaaclab = default_angles_action_sequence

    def_jp_isaaclab = torch.tensor(default_angles_isaaclab, dtype=torch.float32)
    def_jv_isaaclab = torch.zeros_like(def_jp_isaaclab)
    def_rp = torch.tensor([0.0, 0.0, 0.76], dtype=torch.float32)
    def_rr = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)

    # body_names robot   ['pelvis', 'left_hip_pitch_link', 'right_hip_pitch_link', 'waist_yaw_link', 'left_hip_roll_link', 'right_hip_roll_link', 
    #                    'waist_roll_link', 'left_hip_yaw_link', 'right_hip_yaw_link', 'torso_link', 'left_knee_link', 'right_knee_link', 
    #                    'left_shoulder_pitch_link', 'right_shoulder_pitch_link', 'left_ankle_pitch_link', 'right_ankle_pitch_link', 
    #                    'left_shoulder_roll_link', 'right_shoulder_roll_link', 'left_ankle_roll_link', 'right_ankle_roll_link',
    #                    'left_shoulder_yaw_link', 'right_shoulder_yaw_link', 'left_elbow_link', 'right_elbow_link', 'left_wrist_roll_link', 'right_wrist_roll_link', 
    #                    'left_wrist_pitch_link', 'right_wrist_pitch_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link']
    # but we only need 

    # ['pelvis', 'left_hip_roll_link', 'left_knee_link', 'left_ankle_roll_link', 'right_hip_roll_link', 'right_knee_link', 
    # 'right_ankle_roll_link', 'torso_link', 'left_shoulder_roll_link', 'left_elbow_link', 'left_wrist_yaw_link', 
    # 'right_shoulder_roll_link', 'right_elbow_link', 'right_wrist_yaw_link']

    target_body_idx = [ 0,  4, 10, 18,  5, 11, 19,  9, 16, 22, 28, 17, 23, 29]

    m = mujoco.MjModel.from_xml_path(xml_path)

    isaac_joint_names = [
        'left_hip_pitch_joint', 'right_hip_pitch_joint', 'waist_yaw_joint', 'left_hip_roll_joint', 
        'right_hip_roll_joint', 'waist_roll_joint', 'left_hip_yaw_joint', 'right_hip_yaw_joint', 
        'waist_pitch_joint', 'left_knee_joint', 'right_knee_joint', 'left_shoulder_pitch_joint', 
        'right_shoulder_pitch_joint', 'left_ankle_pitch_joint', 'right_ankle_pitch_joint', 
        'left_shoulder_roll_joint', 'right_shoulder_roll_joint', 'left_ankle_roll_joint', 
        'right_ankle_roll_joint', 'left_shoulder_yaw_joint', 'right_shoulder_yaw_joint', 
        'left_elbow_joint', 'right_elbow_joint', 'left_wrist_roll_joint', 'right_wrist_roll_joint', 
        'left_wrist_pitch_joint', 'right_wrist_pitch_joint', 'left_wrist_yaw_joint', 'right_wrist_yaw_joint']
    
    mujoco_joint_names = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", 
                          "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint", 
                          "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", 
                          "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint", 
                          "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", 
                          "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", 
                          "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", 
                          "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", 
                          "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
    mujoco_name2id = {name: i for i, name in enumerate(mujoco_joint_names)}
    isaac_name2id = {name: i for i, name in enumerate(isaac_joint_names)}
    mujoco2isaac_idxs = [mujoco_name2id[name] for name in isaac_joint_names]
    mujoco2isaac_idxs = torch.tensor(mujoco2isaac_idxs, dtype=torch.long)
    isaac2mujoco_idxs = [isaac_name2id[name] for name in mujoco_joint_names]
    isaac2mujoco_idxs = torch.tensor(isaac2mujoco_idxs, dtype=torch.long)

    print("*********")
    print(simulation_dt)
    motion_loader = MultiMotionLoader(
        motion_files=["/home/dm/rl_sar_locoAny/src/rl_sar_zoo/g1_description/mjcf/climbing_data/climb_14_z_scale_1.0/retarget_poses_g1_interact_29dof.npz"], 
        body_indexes=target_body_idx,
        sim_hz=1.0 / simulation_dt,
        device="cpu",
        fix_yaw_offsets=[0.5],
        robot_default_joint_pos=def_jp_isaaclab,
        robot_default_joint_vel=def_jv_isaaclab,
        robot_default_root_pos=def_rp,
        robot_default_root_rot=def_rr)
    
    mujoco2isaac_idxs = mujoco2isaac_idxs.to(motion_loader.device)
    isaac2mujoco_idxs = isaac2mujoco_idxs.to(motion_loader.device)
    

    # ---------------------------------------------------------------------------


    init_motion_id = torch.tensor([0], device=motion_loader.device, dtype=torch.long)
    init_time_step = torch.tensor([0], device=motion_loader.device, dtype=torch.long)
    init_ref_pos = motion_loader.get_body_pos_w(init_motion_id, init_time_step)
    init_ref_quat = motion_loader.get_body_quat_w(init_motion_id, init_time_step)
    init_ref_qj_isaac = motion_loader.get_joint_pos(init_motion_id, init_time_step)
    ref_start_root_pos = init_ref_pos[0, 0, :].cpu().numpy()
    ref_start_root_quat = init_ref_quat[0, 0, :].cpu().numpy()

    # print("init_ref_qj_isaac:",init_ref_qj_isaac.shape)
    # print("init_ref_qj_isaac[0, :]:",init_ref_qj_isaac[0, :].shape)
    # print("isaac2mujoco_idxs:",isaac2mujoco_idxs.shape)
    # exit(0)
    ref_start_joint_pos_mujoco = init_ref_qj_isaac[0, :][isaac2mujoco_idxs]
    ref_start_joint_pos_numpy = ref_start_joint_pos_mujoco.cpu().numpy()
    d.qpos[:3] = ref_start_root_pos
    d.qpos[3:7] = ref_start_root_quat
    
    d.qpos[7:] = ref_start_joint_pos_numpy
    d.qvel[:] = 0.0
    # mujoco.mj_forward(m, d)

    #last_raw_action = torch.zeros(29, device=motion_loader.device, dtype=torch.float32)

    '''
    current_q_mujoco = torch.tensor(d.qpos[7:], dtype=torch.float32, device=motion_loader.device)
    current_q_isaac = current_q_mujoco[mujoco2isaac_idxs]
    target_dof_pos_isaaclab = current_q_isaac.cpu().numpy().copy()
    initial_action = (target_dof_pos_isaaclab - default_angles_isaaclab) / action_scale_isaaclab
    last_raw_action = torch.tensor(initial_action, dtype=torch.float32, device=motion_loader.device)
    '''
    history_length = 10
    obs_history_buffer = torch.zeros(1, history_length, 95, dtype=torch.float32, device=motion_loader.device)

    last_raw_action = torch.zeros(29, dtype=torch.float32, device=motion_loader.device)



    fake_scan_x = torch.linspace(-0.8, 0.8, 17, device=motion_loader.device)
    fake_scan_y = torch.linspace(-0.5, 0.5, 11, device=motion_loader.device)
    grid_x, grid_y = torch.meshgrid(fake_scan_x, fake_scan_y, indexing='ij')
    local_scan_offsets = torch.stack(
        [grid_x.flatten(),
        grid_y.flatten(),
        torch.zeros(187,
        device=motion_loader.device)], dim=1)

    

    
    # load policy
    policy = torch.jit.load(policy_path)
    policy.eval()
    paused = False 
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 1.0]
        viewer.cam.distance = 8.0
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -15
        # Close the viewer automatically after simulation_duration wall-seconds.
        start = time.time()
        while viewer.is_running() and time.time() - start < simulation_duration:
            real_joint_pos_mujoco_numpy = d.qpos[7:]
            real_joint_pos_mujoco = torch.tensor(real_joint_pos_mujoco_numpy, dtype=torch.float32, device=motion_loader.device)
            real_joint_pos_isaaclab = real_joint_pos_mujoco[mujoco2isaac_idxs]
            real_joint_vel_mujoco_numpy = d.qvel[6:]
            real_joint_vel_mujoco = torch.tensor(real_joint_vel_mujoco_numpy, dtype=torch.float32, device=motion_loader.device)
            real_joint_vel_isaaclab = real_joint_vel_mujoco[mujoco2isaac_idxs]
            q_isaac_numpy = real_joint_pos_isaaclab.cpu().numpy()
            dq_isaac_numpy = real_joint_vel_isaaclab.cpu().numpy()
            step_start = time.time()

            target_motion_id = torch.tensor([0], device=motion_loader.device, dtype=torch.long)
            target_time_step = torch.tensor([counter], device=motion_loader.device, dtype=torch.long)
            target_joint_vel_isaaclab = motion_loader.get_joint_vel(target_motion_id, target_time_step)
            target_joint_vel_isaaclab = target_joint_vel_isaaclab.squeeze(0)
            tau_isaaclab_numpy = pd_control(target_dof_pos_isaaclab, q_isaac_numpy, kps, target_joint_vel_isaaclab.cpu().numpy(), dq_isaac_numpy, kds)
            clip_tau_isaaclab_tensor = torch.clip(torch.tensor(tau_isaaclab_numpy, device=motion_loader.device, dtype=torch.float32), 
                                                  min=-torch.tensor(effort_limits, device=motion_loader.device, dtype=torch.float32),
                                                  max=torch.tensor(effort_limits, device=motion_loader.device, dtype=torch.float32))

            #tau_isaac_tensor = torch.tensor(tau_isaaclab_numpy, device=motion_loader.device, dtype=torch.float32)
            tau_mujoco_tensor = clip_tau_isaaclab_tensor[isaac2mujoco_idxs]
            tau_mujoco_numpy = tau_mujoco_tensor.cpu().numpy()
            d.ctrl[:] = tau_mujoco_numpy
            # mj_step can be replaced with code that also evaluates
            # a policy and applies a control signal before stepping the physics.
            mujoco.mj_step(m, d)


            
            
            counter += 1
            if counter % control_decimation == 0:
                # Apply control signal here.

                # create observation
                real_joint_pos_mujoco_numpy = d.qpos[7:]
                real_joint_pos_mujoco = torch.tensor(real_joint_pos_mujoco_numpy, dtype=torch.float32, device=motion_loader.device)
                real_joint_vel_mujoco_numpy = d.qvel[6:]
                real_joint_vel_mujoco = torch.tensor(real_joint_vel_mujoco_numpy, dtype=torch.float32, device=motion_loader.device)
                real_joint_pos_isaaclab = real_joint_pos_mujoco[mujoco2isaac_idxs]
                real_joint_vel_isaaclab = real_joint_vel_mujoco[mujoco2isaac_idxs]


                quat = d.qpos[3:7]
                omega = d.qvel[3:6]

                real_joint_offset_isaaclab = (real_joint_pos_isaaclab - default_angles_isaaclab) * dof_pos_scale
                real_joint_vel_scale_isaaclab = real_joint_vel_isaaclab * dof_vel_scale
                gravity_orientation = get_gravity_orientation(quat)
                omega = omega * ang_vel_scale




                motion_id = torch.tensor([0], device=motion_loader.device, dtype=torch.long)
                real_anchor_pos_w = torch.tensor(d.xpos[torso_id], dtype=torch.float32)
                real_anchor_quat_w = torch.tensor(d.xquat[torso_id], dtype=torch.float32)

                ref_joint_pos = motion_loader.get_joint_pos(motion_id, counter)
                ref_joint_vel = motion_loader.get_joint_vel(motion_id, counter)
                current_ref = torch.cat([ref_joint_pos, ref_joint_vel], dim=1)
                offsets = torch.tensor([10, 30, 60], device=motion_loader.device) 
                future_steps_list = []
                for off in offsets:
                    steps = torch.minimum(counter + off, motion_loader.lengths[motion_id] - 1)
                    future_steps_list.append(steps)
                    
                future_pos_list = []
                for f_step in future_steps_list:
                    ref_pos_w = motion_loader.get_body_pos_w(motion_id, f_step)[:, 0, :]
                    
                    rel_pos_b = quat_apply(quat_inv(real_anchor_quat_w), ref_pos_w - real_anchor_pos_w)
                    future_pos_list.append(rel_pos_b)
                    
                future_obs = torch.cat(future_pos_list, dim=-1) # (N, 9)

                commands_fut= torch.cat([current_ref, future_obs], dim=-1).squeeze(0)
                # shape of commands_fut is 67




                query_motion_ids = torch.tensor([0], device=motion_loader.device, dtype=torch.long)
                query_time_steps = torch.tensor([counter], device=motion_loader.device, dtype=torch.long)
                ref_body_pos_w = motion_loader.get_body_pos_w(query_motion_ids, query_time_steps)
                ref_body_quat_w = motion_loader.get_body_quat_w(query_motion_ids, query_time_steps)
                ref_anchor_pos_w = ref_body_pos_w[:, 0, :]
                ref_anchor_quat_w = ref_body_quat_w[:, 0, :]
                real_anchor_pos_w = real_anchor_pos_w.unsqueeze(0)
                real_anchor_quat_w = real_anchor_quat_w.unsqueeze(0)
                
                pos_diff_b, quat_diff_b = subtract_frame_transforms(
                    real_anchor_pos_w,
                    real_anchor_quat_w,
                    ref_anchor_pos_w,
                    ref_anchor_quat_w,
                )

                pos_diff_b = pos_diff_b.squeeze(0)
                quat_diff_mat_b = matrix_from_quat(quat_diff_b)
                quat_diff_2_cols_b = quat_diff_mat_b[:, :2].reshape(-1)
                # shape of quat_diff_2_cols_b is 6




 
                
                roll, pitch, yaw = euler_xyz_from_quat(real_anchor_quat_w)
                imu_obs = torch.stack((wrap_to_pi(roll), wrap_to_pi(pitch)), dim=1).squeeze(0).to(motion_loader.device)
                # shape of imu_obs is 2
                
                spatial_vel = d.cvel[torso_id]
                real_ang_vel_w = torch.tensor(spatial_vel[:3], dtype=torch.float32)
                real_lin_vel_w = torch.tensor(spatial_vel[3:], dtype=torch.float32)
                quat_w_to_b = quat_inv(real_anchor_quat_w)
                real_lin_vel_b = quat_apply(quat_w_to_b, real_lin_vel_w)
                nosie_lin_vel_b = _apply_field_noise(real_lin_vel_b, "base_lin_vel", device=motion_loader.device)
                real_ang_vel_b = quat_apply(quat_w_to_b, real_ang_vel_w)
                noise_ang_vel_b = _apply_field_noise(real_lin_vel_b, "base_ang_vel", device=motion_loader.device)
                priv_explicit = torch.cat((real_lin_vel_b * 2.0, 
                                           0 * real_lin_vel_b,
                                           0 * real_lin_vel_b), dim=-1).to(motion_loader.device)
                # shape of priv_explicit is 9
                
                
                mass_params_tensor = torch.tensor([3.813, 0.0, 0.0, -0.0760], device=motion_loader.device)
                friction_coeffs_tensor = torch.tensor([0.4369], device=motion_loader.device)
                joint_stiffness_ratio = torch.zeros(29, device=motion_loader.device)
                joint_damping_ratio = torch.zeros(29, device=motion_loader.device)
                priv_latent = torch.cat((mass_params_tensor,
                                         friction_coeffs_tensor,
                                         joint_stiffness_ratio,
                                         joint_damping_ratio), dim=-1).to(motion_loader.device)
                # shape of priv_latent is 63
                

                joint_pos_rel = torch.tensor(real_joint_offset_isaaclab, dtype=torch.float32)
                noise_joint_pos_vel = _apply_field_noise(joint_pos_rel, "joint_pos", device=motion_loader.device)
                joint_vel_rel = torch.tensor(real_joint_vel_scale_isaaclab, dtype=torch.float32) - def_jv_isaaclab
                noise_joint_vel_vel = _apply_field_noise(joint_vel_rel, "joint_vel", device=motion_loader.device)
                
                # we need raw actions instead of scaled and offset actions here!
                obs_buf = torch.cat((
                                    nosie_lin_vel_b, # 3
                                    noise_ang_vel_b, # 3
                                    noise_joint_pos_vel, # 29
                                    noise_joint_vel_vel, # 29
                                    imu_obs, # 2
                                    last_raw_action, # 29
                                    ),dim=-1) # total 95
        
                joint_history_obs = torch.cat([obs_buf, 
                                        priv_explicit, 
                                        priv_latent, 
                                        ],dim=-1)
                # total length of observations is 243
                
                




                obs_tensor = torch.cat([commands_fut, pos_diff_b, quat_diff_2_cols_b, joint_history_obs]).unsqueeze(0)



                measured_heights = torch.ones(187, dtype=torch.float32, device=motion_loader.device)
                measured_heights *= 0.01


                fake_scan_points, fake_scan_mask = forge_fake_height_scan(
                    real_anchor_pos_w, 
                    real_anchor_quat_w, 
                    local_scan_offsets, 
                    motion_loader.device)
                
                bad_mask = torch.zeros(1, 187, dtype=torch.bool, device=motion_loader.device)
                points_centered = fake_scan_points - real_anchor_pos_w
                points_centered = points_centered.unsqueeze(0)
                real_anchor_quat_w_expanded = real_anchor_quat_w.expand(points_centered.shape[1], -1)
                measured_points_b = quat_apply_inverse(real_anchor_quat_w_expanded, points_centered)
                measured_points_b = measured_points_b.to(motion_loader.device).reshape(1, -1)

                perception_vis_obs_buf = torch.cat([imu_obs, real_lin_vel_b, real_ang_vel_b, joint_pos_rel, joint_vel_rel, last_raw_action], dim=-1)
                obs_buf_with_B = perception_vis_obs_buf.unsqueeze(0)
                obs_history_buffer = torch.where(
                    torch.tensor([counter <= 10], device=motion_loader.device)[:, None, None], 
                    torch.stack([perception_vis_obs_buf.unsqueeze(0)] * history_length, dim=1),
                    torch.cat([
                        obs_history_buffer[:, 1:],
                        obs_buf_with_B.unsqueeze(1)
                    ], dim=1)
                )

                perception_obs_tesnor = torch.cat([measured_heights.unsqueeze(0), measured_points_b, bad_mask, obs_history_buffer.reshape(1, -1)], dim=-1)
                
                # policy inference
                raw_action = policy(obs_tensor, perception_obs_tesnor).detach().numpy().squeeze()
                last_raw_action = torch.tensor(raw_action, dtype=torch.float32)
                last_raw_action = last_raw_action[isaaclab2actionsequence_idx]

                #raw_action_tensor = torch.from_numpy(raw_action)
                #ordered_action = raw_action_tensor[action_reorder_idx]
                #raw_action_isaaclab = ordered_action.numpy()
            
                '''
                raw_action is in sequence of:
                ".*_hip_.*", ".*_knee_.*", "waist_.*", ".*_shoulder_.*", ".*_elbow_.*", ".*_ankle_.*", ".*_wrist_.*"
                
                we need to transfer them back to the sequence of:
                ['left_hip_pitch_joint', 'right_hip_pitch_joint', 'waist_yaw_joint', 'left_hip_roll_joint', 
                'right_hip_roll_joint', 'waist_roll_joint', 'left_hip_yaw_joint', 'right_hip_yaw_joint', 'waist_pitch_joint', 
                'left_knee_joint', 'right_knee_joint', 'left_shoulder_pitch_joint', 'right_shoulder_pitch_joint', 
                'left_ankle_pitch_joint', 'right_ankle_pitch_joint', 'left_shoulder_roll_joint', 'right_shoulder_roll_joint', 
                'left_ankle_roll_joint', 'right_ankle_roll_joint', 'left_shoulder_yaw_joint', 'right_shoulder_yaw_joint', 
                'left_elbow_joint', 'right_elbow_joint', 'left_wrist_roll_joint', 'right_wrist_roll_joint', 'left_wrist_pitch_joint', 
                'right_wrist_pitch_joint', 'left_wrist_yaw_joint', 'right_wrist_yaw_joint']
                '''
            
                # transform action to target_dof_pos
                target_dof_pos_isaaclab = raw_action * action_scale_action_sequence + default_angles_isaaclab
                target_dof_pos_isaaclab = torch.from_numpy(target_dof_pos_isaaclab)
            

            # Pick up changes to the physics state, apply perturbations, update options from GUI.
            viewer.sync()
            

            
                                                
           

            # Rudimentary time keeping, will drift relative to wall clock.
            # time_until_next_step = m.opt.timestep - (time.time() - step_start)
            # if time_until_next_step > 0:
            #     time.sleep(time_until_next_step)
