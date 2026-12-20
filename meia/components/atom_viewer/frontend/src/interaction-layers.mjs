// 拖动时重绘代价最高的图层：键轮廓与氢键。
export const EXPENSIVE_LAYER_ROLES = Object.freeze([
  "bond_outlines",
  "hydrogen_bonds",
])


function layerRole(trace) {
  return trace?.meta?.meia_role
}


// 记录当前需要临时隐藏的轨迹及其原本的可见性。
export function expensiveLayerPlan(traces) {
  const plan = []
  for (let index = 0; index < traces.length; index += 1) {
    const role = layerRole(traces[index])
    if (EXPENSIVE_LAYER_ROLES.includes(role)) {
      plan.push({index, role, visible: traces[index].visible ?? true})
    }
  }
  return plan
}


// 隐藏与恢复之间图可能已被 Plotly.react 替换，轨迹下标不再可靠，
// 因此按 meia_role 依次重新定位每一条被隐藏的轨迹。
export function restorationPlan(traces, hidden) {
  const nextIndexByRole = new Map()
  const plan = []
  for (const entry of hidden) {
    const start = nextIndexByRole.get(entry.role) ?? 0
    const index = traces.findIndex(
      (trace, candidate) => candidate >= start && layerRole(trace) === entry.role,
    )
    if (index < 0) {
      continue
    }
    nextIndexByRole.set(entry.role, index + 1)
    plan.push({index, visible: entry.visible})
  }
  return plan
}
