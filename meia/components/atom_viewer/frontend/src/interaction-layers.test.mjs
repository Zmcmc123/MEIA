import assert from "node:assert/strict"
import test from "node:test"

import { expensiveLayerPlan, restorationPlan } from "./interaction-layers.mjs"


const trace = (role, extra = {}) => ({meta: {meia_role: role}, ...extra})


test("only bond outlines and hydrogen bonds are hidden, keeping their visibility", () => {
  const plan = expensiveLayerPlan([
    trace("atoms"),
    trace("bond_outlines"),
    trace("bonds"),
    trace("hydrogen_bonds", {visible: "legendonly"}),
    trace("bond_outlines", {visible: false}),
    trace("selection"),
    {meta: {other: true}},
  ])

  assert.deepEqual(plan, [
    {index: 1, role: "bond_outlines", visible: true},
    {index: 3, role: "hydrogen_bonds", visible: "legendonly"},
    {index: 4, role: "bond_outlines", visible: false},
  ])
  assert.deepEqual(expensiveLayerPlan([trace("atoms"), trace("bonds")]), [])
})


test("hidden layers are restored at their original positions and visibility", () => {
  const hidden = expensiveLayerPlan([
    trace("atoms"),
    trace("bond_outlines"),
    trace("hydrogen_bonds", {visible: "legendonly"}),
  ])
  const sameTraces = [
    trace("atoms", {visible: false}),
    trace("bond_outlines", {visible: false}),
    trace("hydrogen_bonds", {visible: false}),
  ]

  assert.deepEqual(restorationPlan(sameTraces, hidden), [
    {index: 1, visible: true},
    {index: 2, visible: "legendonly"},
  ])
})


test("restoration follows roles after Plotly.react reorders or adds traces", () => {
  const hidden = expensiveLayerPlan([
    trace("bond_outlines"),
    trace("hydrogen_bonds"),
    trace("bond_outlines"),
  ])
  const replaced = [
    trace("hydrogen_bonds", {visible: false}),
    trace("atoms"),
    trace("surface"),
    trace("bond_outlines", {visible: false}),
    trace("bonds"),
    trace("bond_outlines", {visible: false}),
  ]

  assert.deepEqual(restorationPlan(replaced, hidden), [
    {index: 3, visible: true},
    {index: 0, visible: true},
    {index: 5, visible: true},
  ])
})


test("restoration skips layers that no longer exist and never restores foreign traces", () => {
  const hidden = [
    {index: 1, role: "bond_outlines", visible: false},
    {index: 2, role: "hydrogen_bonds", visible: true},
  ]

  assert.deepEqual(
    restorationPlan([trace("atoms"), trace("bonds"), trace("bond_outlines")], hidden),
    [{index: 2, visible: false}],
  )
  assert.deepEqual(restorationPlan([trace("atoms")], hidden), [])
  assert.deepEqual(restorationPlan([trace("atoms")], []), [])
})
