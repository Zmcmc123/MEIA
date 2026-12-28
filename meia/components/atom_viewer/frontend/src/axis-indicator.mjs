// 晶轴方向指示的纯数学部分：不接触 DOM，也不读取 Plotly。
//
// 约定与 Python 的 CameraState.rotation_matrix 相同：矩阵列依次为
// right、correctedUp、-view，晶格矢量按行向量投影
//   d = v @ R = (屏幕 x 向右, 屏幕 y 向上, 朝向观察者的深度)
// 正交投影下 (d.x, d.y) 就是箭头在屏幕上的方向。

export const NORMAL_MARKER_FRACTION = 0.12
export const AXIS_LABELS = Object.freeze(["a", "b", "c"])


function isFiniteNumber(value) {
  return typeof value === "number" && Number.isFinite(value)
}


function isFiniteMatrix(value, rows, columns) {
  return (
    Array.isArray(value)
    && value.length === rows
    && value.every(
      row => Array.isArray(row) && row.length === columns && row.every(isFiniteNumber),
    )
  )
}


// 行向量乘法：d[i] = Σ_j v[j] * matrix[j][i]。
function rotateRowVector(vector, matrix) {
  return [0, 1, 2].map(column =>
    vector[0] * matrix[0][column]
    + vector[1] * matrix[1][column]
    + vector[2] * matrix[2][column])
}


// 每个晶轴返回 { label, kind: "arrow" | "normal", dx, dy }：
// - arrow：屏幕上的单位方向 (dx, dy)，三个箭头因此等长；
// - normal：投影长度不足旋转后三维长度的 NORMAL_MARKER_FRACTION，
//   轴几乎沿视线方向，(dx, dy) 固定为 (0, 0)，facing 区分正轴朝向和背向观察者。
// 非法输入或零长度晶轴一律隐藏（返回空数组）。
export function axisDirections(rotationMatrix, vectors) {
  if (!isFiniteMatrix(rotationMatrix, 3, 3) || !isFiniteMatrix(vectors, 3, 3)) {
    return []
  }

  const directions = []
  for (const [index, label] of AXIS_LABELS.entries()) {
    const [x, y, depth] = rotateRowVector(vectors[index], rotationMatrix)
    const screenLength = Math.hypot(x, y)
    const length = Math.hypot(x, y, depth)
    // 零长度晶轴没有方向可言：整体隐藏，而不是画出一根退化或缺失的箭头。
    if (length === 0) {
      return []
    }
    if (screenLength < NORMAL_MARKER_FRACTION * length) {
      directions.push({ label, kind: "normal", dx: 0, dy: 0, facing: depth > 0 ? "toward" : "away" })
    } else {
      // 三个箭头等长：只保留屏幕上的单位方向；`|| 0` 把 -0 归一成 0。
      directions.push({ label, kind: "arrow", dx: x / screenLength || 0, dy: y / screenLength || 0 })
    }
  }
  return directions
}
