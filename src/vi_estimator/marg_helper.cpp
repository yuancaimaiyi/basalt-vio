/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git

Copyright (c) 2019, Vladyslav Usenko and Nikolaus Demmel.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#include <basalt/utils/assert.h>
#include <basalt/vi_estimator/marg_helper.h>

// =====================================================================================
// MargHelper —— 滑窗边缘化的三种实现：把"要丢的"变量折叠成"要留的"的先验
// -------------------------------------------------------------------------------------
//   背景：滑窗 VIO 随时间会把老关键帧/IMU 状态扔出窗口，但它们携带的信息不能丢，
//         需要变成一个关于 "剩余变量" 的高斯先验 (Schur complement)。
//         写成最小二乘形式就是 argmin || marg_sqrt_H · x + marg_sqrt_b ||^2。
//
//   三个入口，对应三种表示组合（输入格式 → 输出格式）：
//
//     ┌───────────────────────────────────────────────────────────────────────┐
//     │ 函数名                     输入          输出         用法             │
//     ├───────────────────────────────────────────────────────────────────────┤
//     │ marginalizeHelperSqToSq    H, b          H', b'       传统 BA, 平方 H  │
//     │ marginalizeHelperSqToSqrt  H, b          √H', √b'     桥接：Sq→√       │
//     │ marginalizeHelperSqrtToSqrt Q2Jp, Q2r    √H', √b'     纯 √BA 推荐      │
//     └───────────────────────────────────────────────────────────────────────┘
//
//   √ 形式的好处：fp32 下条件数平方根倍改善，sqrt_keypoint_vio 默认走 SqrtToSqrt。
//
//   通用流程 (以 SqToSq 为例):
//     1. 用 Permutation 把 idx_to_keep 排前面、idx_to_marg 排后面，H/b 重排成 [[Hkk Hkm; Hmk Hmm], [bk; bm]]
//     2. 对 Hmm 做 COD 伪逆 (completeOrthogonalDecomposition) —— 比 SVD 快, 比 LDLT 稳，
//        实验选出来的折衷 (注释里有列明放弃的方案)
//     3. 应用 Schur complement:
//           H' = Hkk − Hkm · Hmm^{-1} · Hmk
//           b' = bk  − Hkm · Hmm^{-1} · bm
//     4. 返回 H'/b' 作为下一轮优化的先验
//
//   FEJ (First Estimate Jacobians) 怎么保证：
//     调用方 (sqrt_keypoint_vio::marginalize) 在把 H/b 送进来之前已经把要 marg 的变量
//     的线性化点锁死（_lin 版本），下一轮围绕这个固定点重线性化保持零空间一致性，
//     防止重新线性化把 gauge freedom (xyz + yaw) 吸收成假信息导致漂移。
// =====================================================================================

namespace basalt {

// 传统 Schur complement：输入输出都是 H/b (平方形式)。
//   核心步骤：排列 → 对 Hmm 做 COD 伪逆 → H' = Hkk − Hkm·Hmm^{-1}·Hmk，b' 同理。
//   用 COD 而不是 LDLT 是因为 Hmm 接近奇异时 LDLT 会炸；用 COD 而不是 SVD 是因为更快。
//   注意 abs_H / abs_b 原地被排列然后 resize(0)，调用方不要再用。
template <class Scalar_>
void MargHelper<Scalar_>::marginalizeHelperSqToSq(MatX& abs_H, VecX& abs_b, const std::set<int>& idx_to_keep,
                                                  const std::set<int>& idx_to_marg, MatX& marg_H, VecX& marg_b) {
  int keep_size = idx_to_keep.size();
  int marg_size = idx_to_marg.size();

  BASALT_ASSERT(keep_size + marg_size == abs_H.cols());

  // Fill permutation matrix
  Eigen::Matrix<int, Eigen::Dynamic, 1> indices(idx_to_keep.size() + idx_to_marg.size());

  {
    auto it = idx_to_keep.begin();
    for (size_t i = 0; i < idx_to_keep.size(); i++) {
      indices[i] = *it;
      it++;
    }
  }

  {
    auto it = idx_to_marg.begin();
    for (size_t i = 0; i < idx_to_marg.size(); i++) {
      indices[idx_to_keep.size() + i] = *it;
      it++;
    }
  }

  const Eigen::PermutationWrapper<Eigen::Matrix<int, Eigen::Dynamic, 1>> p(indices);

  const Eigen::PermutationMatrix<Eigen::Dynamic> pt = p.transpose();

  abs_b.applyOnTheLeft(pt);
  abs_H.applyOnTheLeft(pt);
  abs_H.applyOnTheRight(p);

  // Use of fullPivLu compared to alternatives was determined experimentally. It
  // is more stable than ldlt when the matrix is numerically close ot
  // indefinite, but it is faster than the even more stable
  // fullPivHouseholderQr.

  //  auto H_mm_decomposition =
  //      abs_H.bottomRightCorner(marg_size, marg_size).ldlt();

  //  auto H_mm_decomposition =
  //      abs_H.bottomRightCorner(marg_size, marg_size).fullPivLu();
  //  MatX H_mm_inv = H_mm_decomposition.inverse();

  //  auto H_mm_decomposition =
  //      abs_H.bottomRightCorner(marg_size, marg_size).colPivHouseholderQr();

  // DO NOT USE!!!
  // Pseudoinverse with SVD. Uses iterative method and results in severe low
  // accuracy. Use the version below (COD) for pseudoinverse
  //  auto H_mm_decomposition =
  //      abs_H.bottomRightCorner(marg_size, marg_size)
  //          .jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV);

  // Eigen version of pseudoinverse
  auto H_mm_decomposition = abs_H.bottomRightCorner(marg_size, marg_size).completeOrthogonalDecomposition();
  MatX H_mm_inv = H_mm_decomposition.pseudoInverse();

  // Should be more numerially stable version of:
  abs_H.topRightCorner(keep_size, marg_size) *= H_mm_inv;
  //  abs_H.topRightCorner(keep_size, marg_size) =
  //      H_mm_decomposition
  //          .solve(abs_H.topRightCorner(keep_size, marg_size).transpose())
  //          .transpose();

  marg_H = abs_H.topLeftCorner(keep_size, keep_size);
  marg_b = abs_b.head(keep_size);

  marg_H -= abs_H.topRightCorner(keep_size, marg_size) * abs_H.bottomLeftCorner(marg_size, keep_size);
  marg_b -= abs_H.topRightCorner(keep_size, marg_size) * abs_b.tail(marg_size);

  abs_H.resize(0, 0);
  abs_b.resize(0);
}

// 桥接版：输入是 H/b (平方形式)，输出是 √H / √b (开方形式)。
//   先按 SqToSq 做 Schur 得到 marg_H / marg_b, 再用 LDLT 分解:
//       marg_H = P^T · L · D · L^T · P
//   取 marg_sqrt_H = √D · L^T · P，使得 marg_sqrt_H^T · marg_sqrt_H == marg_H。
//   对应的 √b 由 marg_b = √H^T · √b 反解: √b = √D^{-1} · L^{-1} · P · marg_b。
//   D 里负值 (数值噪声导致) clamp 到 0, D≈0 的分量对应 b=0 — 等价于那个方向无约束。
//   用途：旧版 pipeline 的 H/b 想接入新版 √BA 优化器时的过渡。
template <class Scalar_>
void MargHelper<Scalar_>::marginalizeHelperSqToSqrt(MatX& abs_H, VecX& abs_b, const std::set<int>& idx_to_keep,
                                                    const std::set<int>& idx_to_marg, MatX& marg_sqrt_H,
                                                    VecX& marg_sqrt_b) {
  // TODO: We might lose the strong initial pose prior if there are no obs
  // during marginalization (e.g. during first marginalization). Unclear when
  // this can happen. Keeping keyframes w/o any points in the optimization
  // window might not make sense. --> Double check if and when this currently
  // occurs. If no, add asserts. If yes, somehow deal with it differently.

  int keep_size = idx_to_keep.size();
  int marg_size = idx_to_marg.size();

  BASALT_ASSERT(keep_size + marg_size == abs_H.cols());

  // Fill permutation matrix
  Eigen::Matrix<int, Eigen::Dynamic, 1> indices(idx_to_keep.size() + idx_to_marg.size());

  {
    auto it = idx_to_keep.begin();
    for (size_t i = 0; i < idx_to_keep.size(); i++) {
      indices[i] = *it;
      it++;
    }
  }

  {
    auto it = idx_to_marg.begin();
    for (size_t i = 0; i < idx_to_marg.size(); i++) {
      indices[idx_to_keep.size() + i] = *it;
      it++;
    }
  }

  const Eigen::PermutationWrapper<Eigen::Matrix<int, Eigen::Dynamic, 1>> p(indices);

  const Eigen::PermutationMatrix<Eigen::Dynamic> pt = p.transpose();

  abs_b.applyOnTheLeft(pt);
  abs_H.applyOnTheLeft(pt);
  abs_H.applyOnTheRight(p);

  // Use of fullPivLu compared to alternatives was determined experimentally. It
  // is more stable than ldlt when the matrix is numerically close ot
  // indefinite, but it is faster than the even more stable
  // fullPivHouseholderQr.

  //  auto H_mm_decomposition =
  //      abs_H.bottomRightCorner(marg_size, marg_size).ldlt();

  //  auto H_mm_decomposition =
  //      abs_H.bottomRightCorner(marg_size, marg_size).fullPivLu();
  //  MatX H_mm_inv = H_mm_decomposition.inverse();

  //  auto H_mm_decomposition =
  //      abs_H.bottomRightCorner(marg_size, marg_size).colPivHouseholderQr();

  // DO NOT USE!!!
  // Pseudoinverse with SVD. Uses iterative method and results in severe low
  // accuracy. Use the version below (COD) for pseudoinverse
  //  auto H_mm_decomposition =
  //      abs_H.bottomRightCorner(marg_size, marg_size)
  //          .jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV);

  // Eigen version of pseudoinverse
  auto H_mm_decomposition = abs_H.bottomRightCorner(marg_size, marg_size).completeOrthogonalDecomposition();
  MatX H_mm_inv = H_mm_decomposition.pseudoInverse();

  // Should be more numerially stable version of:
  abs_H.topRightCorner(keep_size, marg_size) *= H_mm_inv;
  //  abs_H.topRightCorner(keep_size, marg_size).noalias() =
  //      H_mm_decomposition.solve(abs_H.bottomLeftCorner(marg_size, keep_size))
  //          .transpose();

  MatX marg_H;
  VecX marg_b;

  marg_H = abs_H.topLeftCorner(keep_size, keep_size);
  marg_b = abs_b.head(keep_size);

  marg_H -= abs_H.topRightCorner(keep_size, marg_size) * abs_H.bottomLeftCorner(marg_size, keep_size);
  marg_b -= abs_H.topRightCorner(keep_size, marg_size) * abs_b.tail(marg_size);

  Eigen::LDLT<Eigen::Ref<MatX>> ldlt(marg_H);

  VecX D_sqrt = ldlt.vectorD().array().max(0).sqrt().matrix();

  // After LDLT, we have
  //     marg_H == P^T*L*D*L^T*P,
  // so we compute the square root as
  //     marg_sqrt_H = sqrt(D)*L^T*P,
  // such that
  //     marg_sqrt_H^T marg_sqrt_H == marg_H.
  marg_sqrt_H.setIdentity(keep_size, keep_size);
  marg_sqrt_H = ldlt.transpositionsP() * marg_sqrt_H;
  marg_sqrt_H = ldlt.matrixU() * marg_sqrt_H;  // U == L^T
  marg_sqrt_H = D_sqrt.asDiagonal() * marg_sqrt_H;

  // For the right hand side, we want
  //     marg_b == marg_sqrt_H^T * marg_sqrt_b
  // so we compute
  //     marg_sqrt_b = (marg_sqrt_H^T)^-1 * marg_b
  //                 = (P^T*L*sqrt(D))^-1 * marg_b
  //                 = sqrt(D)^-1 * L^-1 * P * marg_b
  marg_sqrt_b = ldlt.transpositionsP() * marg_b;
  ldlt.matrixL().solveInPlace(marg_sqrt_b);

  // We already clamped negative values in D_sqrt to 0 above, but for values
  // close to 0 we set b to 0.
  for (int i = 0; i < marg_sqrt_b.size(); ++i) {
    if (D_sqrt(i) > std::sqrt(std::numeric_limits<Scalar>::min()))
      marg_sqrt_b(i) /= D_sqrt(i);
    else
      marg_sqrt_b(i) = 0;
  }

  //  std::cout << "marg_sqrt_H diff: "
  //            << (marg_sqrt_H.transpose() * marg_sqrt_H - marg_H).norm() << "
  //            "
  //            << marg_H.norm() << std::endl;

  //  std::cout << "marg_sqrt_b diff: "
  //            << (marg_sqrt_H.transpose() * marg_sqrt_b - marg_b).norm()
  //            << std::endl;

  abs_H.resize(0, 0);
  abs_b.resize(0);
}

// 纯 √BA 版 (sqrt_keypoint_vio 默认走这里)：输入输出都是 √ 形式，全程不碰 H。
//   输入 Q2Jp / Q2r 是所有 LMB 消过 landmark 后的 pose-only 残差系统 (竖直拼起来)。
//   做法：对 Q2Jp 的列再做一次 Householder QR，按 "idx_to_marg 排前面, idx_to_keep 排后面" 的顺序：
//       ┌ marg_rank 行 ┐    [R_mm  R_mk ]   ← 这些行完全由要 marg 的列贡献，丢掉
//       │ 其余 keep 行 │    [ 0    R_kk ]   ← 新的 √H'，就是对剩余变量的边缘先验
//       └              ┘    [Q^T r]        ← 对应的 √b'
//   秩亏保护：|beta| < √eps 认为该列已线性相关，置 0 跳过累计 rank。
//   相比 SqToSq：中间不构造 H = J^T J（平方运算放大条件数），fp32 下 FEJ 零空间保得更干净。
template <class Scalar_>
void MargHelper<Scalar_>::marginalizeHelperSqrtToSqrt(MatX& Q2Jp, VecX& Q2r, const std::set<int>& idx_to_keep,
                                                      const std::set<int>& idx_to_marg, MatX& marg_sqrt_H,
                                                      VecX& marg_sqrt_b) {
  Eigen::Index keep_size = idx_to_keep.size();
  Eigen::Index marg_size = idx_to_marg.size();

  BASALT_ASSERT(keep_size + marg_size == Q2Jp.cols());
  BASALT_ASSERT(Q2Jp.rows() == Q2r.rows());

  // Fill permutation matrix
  Eigen::Matrix<int, Eigen::Dynamic, 1> indices(idx_to_keep.size() + idx_to_marg.size());

  {
    auto it = idx_to_marg.begin();
    for (size_t i = 0; i < idx_to_marg.size(); i++) {
      indices[i] = *it;
      it++;
    }
  }

  {
    auto it = idx_to_keep.begin();
    for (size_t i = 0; i < idx_to_keep.size(); i++) {
      indices[idx_to_marg.size() + i] = *it;
      it++;
    }
  }

  // TODO: check if using TranspositionMatrix is faster
  const Eigen::PermutationWrapper<Eigen::Matrix<int, Eigen::Dynamic, 1>> p(indices);

  Q2Jp.applyOnTheRight(p);

  Eigen::Index marg_rank = 0;
  Eigen::Index total_rank = 0;

  {
    const Scalar rank_threshold = std::sqrt(std::numeric_limits<Scalar>::epsilon());

    const Eigen::Index rows = Q2Jp.rows();
    const Eigen::Index cols = Q2Jp.cols();

    VecX tempVector;
    tempVector.resize(cols + 1);
    Scalar* tempData = tempVector.data();

    for (Eigen::Index k = 0; k < cols && total_rank < rows; ++k) {
      Eigen::Index remainingRows = rows - total_rank;
      Eigen::Index remainingCols = cols - k - 1;

      Scalar beta;
      Scalar hCoeff;
      Q2Jp.col(k).tail(remainingRows).makeHouseholderInPlace(hCoeff, beta);

      if (std::abs(beta) > rank_threshold) {
        Q2Jp.coeffRef(total_rank, k) = beta;

        Q2Jp.bottomRightCorner(remainingRows, remainingCols)
            .applyHouseholderOnTheLeft(Q2Jp.col(k).tail(remainingRows - 1), hCoeff, tempData + k + 1);
        Q2r.tail(remainingRows).applyHouseholderOnTheLeft(Q2Jp.col(k).tail(remainingRows - 1), hCoeff, tempData + cols);
        total_rank++;
      } else {
        Q2Jp.coeffRef(total_rank, k) = 0;
      }

      // Overwrite householder vectors with 0
      Q2Jp.col(k).tail(remainingRows - 1).setZero();

      // Save the rank of marginalize-out part
      if (k == marg_size - 1) {
        marg_rank = total_rank;
      }
    }
  }

  Eigen::Index keep_valid_rows = std::max(total_rank - marg_rank, Eigen::Index(1));

  marg_sqrt_H = Q2Jp.block(marg_rank, marg_size, keep_valid_rows, keep_size);
  marg_sqrt_b = Q2r.segment(marg_rank, keep_valid_rows);

  Q2Jp.resize(0, 0);
  Q2r.resize(0);
}

// //////////////////////////////////////////////////////////////////
// instatiate templates

// Note: double specialization is unconditional, b/c NfrMapper depends on it.
// #ifdef BASALT_INSTANTIATIONS_DOUBLE
template class MargHelper<double>;
// #endif

#ifdef BASALT_INSTANTIATIONS_FLOAT
template class MargHelper<float>;
#endif

}  // namespace basalt
