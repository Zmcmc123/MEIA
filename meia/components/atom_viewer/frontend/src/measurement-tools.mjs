import {followReplicas, instanceKey, measure, measurementSpecs, resolveHistory, rowsFromNumbers, sameInstances} from "./measurement.mjs"
import {angle, atomLabel, distance, ink, measurementMarks} from "./measurement-marks.mjs"

const storageKey = "meia.measurements.v1"
const letters = ["A","B","C"]

function restore(structureId, history, atomNumbers, angleNumbers) {
  try {
    const saved = JSON.parse(sessionStorage.getItem(storageKey))
    if (saved?.structureId !== structureId || !Array.isArray(saved.records)) return []
    history.open = saved.open === true
    atomNumbers.checked = saved.atomNumbers === true
    angleNumbers.checked = saved.angleNumbers === true
    return saved.records.filter(r => Number.isSafeInteger(r?.id) && r.id > 0 &&
      typeof r.mic === "boolean" && typeof r.shown === "boolean" &&
      Array.isArray(r.keys) && [2,3].includes(r.keys.length) &&
      r.keys.every(k => Array.isArray(k) && k.length === 4 && k.every(Number.isSafeInteger)))
      .map(r => ({...r, active:r.id === saved.activeId}))
  } catch {
    return []
  }
}

export function measurementTools(text, schedule, onModeChange) {
  const buttons = [...document.querySelectorAll("[data-measure]")]
  const panel = document.querySelector("#measure-panel")
  const wrap = document.querySelector("#viewer-wrap")
  const form = document.querySelector("#measure-form")
  const input = document.querySelector("#measure-numbers")
  const submit = document.querySelector("#measure-submit")
  const mic = document.querySelector("#measure-mic")
  const numberOptions = document.querySelector("#measure-number-options")
  const atomNumbers = document.querySelector("#measure-atom-numbers")
  const angleNumbers = document.querySelector("#measure-angle-numbers")
  const periodic = document.querySelector("#measure-periodic")
  const undo = document.querySelector("#measure-undo")
  const clear = document.querySelector("#measure-clear")
  const result = document.querySelector("#measure-result")
  const atoms = document.querySelector("#measure-atoms")
  const hint = document.querySelector("#measure-hint")
  const history = document.querySelector("#measure-history")
  const list = document.querySelector("#measure-list")
  const total = document.querySelector("#measure-count")
  const exportNote = document.querySelector("#measure-export-note")
  const clearAll = document.querySelector("#measure-clear-all")
  let scene, mode, current, rows = [], records = [], structureId, activeId, nextId = 1

  function refreshList() {
    history.hidden = !records.length
    atomNumbers.parentElement.hidden = mode !== "distance" && !records.some(r => r.keys.length === 2)
    angleNumbers.parentElement.hidden = mode !== "angle" && !records.some(r => r.keys.length === 3)
    const target = mode ? undo : list
    if (numberOptions.nextElementSibling !== target) target.before(numberOptions)
    total.textContent = text("measure.history",{total:records.length})
    clearAll.textContent = text("measure.removeAll")
    const items = records.map(record => {
      const item = document.createElement("div")
      const label = document.createElement("label")
      const check = document.createElement("input")
      check.type = "checkbox"
      check.setAttribute("aria-label",text("measure.show",{id:record.id}))
      check.checked = record.shown
      check.disabled = !record.current
      check.onchange = () => {
        record.shown = check.checked
        save()
        schedule()
      }
      const value = document.createElement("strong")
      const m = record.current
      value.style.color = ink(record.keys.length === 3)
      value.textContent = record.id + " · " + (!m ? text("measure.unavailable") :
        m.angle == null ? distance(m.length) : angle(m.angle))
      label.append(check,value)
      if (m) {
        const names = record.rows.map(i => atomLabel(scene.symbols[i],scene.source[i]))
        const detail = m.angle != null ? " · "+distance(m.length)+" / "+distance(m.second) : ""
        label.append(names.join(" – ")+detail+" · "+text(record.mic ? "measure.mic" : "measure.direct"))
      }
      const remove = document.createElement("button")
      remove.type = "button"
      remove.className = "tool-button"
      remove.textContent = text("measure.remove")
      remove.onclick = () => {
        if (activeId === record.id) resetDraft()
        records = records.filter(r => r.id !== record.id)
        update()
      }
      item.append(label,remove)
      return item
    })
    list.replaceChildren(...items)
    save()
  }

  function save() {
    try {
      const data = records.map(({id,keys,mic,shown}) => ({id,keys,mic,shown}))
      sessionStorage.setItem(storageKey,JSON.stringify({
        structureId,activeId,records:data,open:history.open,atomNumbers:atomNumbers.checked,
        angleNumbers:angleNumbers.checked,
      }))
    } catch {
      // Keep the live list usable when storage is unavailable.
    }
  }

  history.addEventListener("toggle", save)
  numberOptions.addEventListener("change", () => {
    save()
    schedule()
  })

  function resetDraft() {
    activeId = null
    rows = []
    input.value = ""
  }

  function retract() {
    if (activeId) records = records.filter(r => r.id !== activeId)
    activeId = null
  }

  function finish() {
    if (rows.length !== count()) return
    const useMic = Boolean(mic.checked && scene.measurementCell?.basis)
    const value = measure(rows.map(i => scene.points[i]),mode,useMic ? scene.measurementCell : null)
    if (value.degenerate) {
      retract()
      return
    }
    const previous = records.find(r => r.id === activeId)
    if (previous) {
      previous.current = value
      previous.mic = useMic
    } else {
      activeId = nextId++
      records.push({id:activeId,keys:rows.map(i => instanceKey(scene,i)),
        rows:[...rows],mic:useMic,shown:true,current:value})
    }
  }
  const count = () => mode === "angle" ? 3 : 2

  function update(error = "", notify = true) {
    for (const b of buttons) b.setAttribute("aria-pressed", String(mode === b.dataset.measure))
    refreshList()
    panel.hidden = !mode
    wrap.classList.toggle("measure-active", Boolean(mode))
    if (notify) schedule()
    if (!mode) return
    const cell = scene.measurementCell
    const useMic = mic.checked && Boolean(cell?.basis)
    current = measure(rows.map(i => scene.points[i]), mode, useMic ? cell : null)
    const complete = rows.length === count()
    const {length, angle:degrees, second, degenerate, shifted} = current
    undo.disabled = rows.length === 0
    clear.disabled = !rows.length && !input.value
    input.placeholder = count() === 3 ? "1, 2, 3" : "1, 2"
    const names = rows.map((r,i) => letters[i] + " " + atomLabel(scene.symbols[r],scene.source[r]))
    atoms.textContent = names.join("  ·  ")
    result.textContent = degrees != null
      ? "∠ABC " + angle(degrees) + "   ·   AB " + distance(length) + "   ·   BC " + distance(second)
      : length != null ? "AB " + distance(length) : ""
    if (degenerate && !error) error = text("measure.undefined")
    hint.classList.toggle("error", Boolean(error))
    const notes = [complete ? text("measure.again") : text("measure." + mode + "_hint")]
    if (cell?.invalid) notes.push(text("measure.invalid_cell"))
    else if (!useMic) notes.push(text("measure.direct"))
    if (shifted?.some(Boolean)) notes.push(text("measure.shifted"))
    hint.textContent = error || notes.join(" ")
  }

  function setMode(next) {
    mode = next
    onModeChange(Boolean(mode))
    resetDraft()
    update()
  }

  for (const b of buttons) {
    b.addEventListener("click", () => setMode(mode === b.dataset.measure ? null : b.dataset.measure))
  }
  document.addEventListener("keydown", e => {
    if (mode && e.key === "Escape") setMode(null)
  })
  form.addEventListener("submit", e => {
    e.preventDefault()
    const indices = rowsFromNumbers(input.value, scene.source, count())
    activeId = null
    if (!indices) {
      rows = []
      return update(text("measure.invalid_input", {n:count()}))
    }
    rows = indices
    finish()
    update()
  })
  input.addEventListener("input", () => { clear.disabled = !rows.length && !input.value })
  mic.addEventListener("change", () => { finish(); update() })
  undo.addEventListener("click", () => {
    retract()
    rows.pop()
    input.value = ""
    update()
  })
  clear.addEventListener("click", () => {
    retract()
    resetDraft()
    update()
  })
  clearAll.addEventListener("click", () => {
    records = []
    nextId = 1
    resetDraft()
    update()
  })

  return {
    get active() { return Boolean(mode) },
    close() { if (mode) setMode(null) },
    enable(enabled) {
      for (const button of buttons) button.disabled = !enabled
    },
    setScene(next, id, include, playback = false) {
      const changed = structureId !== id
      if (changed) {
        structureId = id
        history.open = false
        atomNumbers.checked = false
        angleNumbers.checked = false
        records = restore(id, history, atomNumbers, angleNumbers)
        nextId = records.reduce((n,r) => Math.max(r.id+1,n),1)
      }
      if (!changed) records = followReplicas(records,scene,next)
      if (playback && records.length === 0 && !mode) {
        scene = next
        return
      }
      if (!playback) exportNote.textContent = text(include ? "measure.with_marks" : "measure.without_marks")
      records = resolveHistory(records,next)
      const tracking = !changed && scene?.replicas && next.replicas &&
        rows.every(i => scene.source[i] === next.source[i] && scene.replicas[i].join() === next.replicas[i]?.join())
      if (changed || !scene || (!tracking && !sameInstances(scene, next, rows))) {
        resetDraft()
        if (changed) {
          const saved = next.replicas && records.find(r => r.active && r.current)
          mode = saved ? (saved.rows.length === 2 ? "distance" : "angle") : null
          mic.checked = saved ? saved.mic : true
          if (saved) {
            rows = [...saved.rows]
            activeId = saved.id
          }
        }
      }
      scene = next
      for (const b of buttons) {
        b.textContent = text("measure." + b.dataset.measure)
        b.title = text("measure." + b.dataset.measure + "_hint") + " " + text("measure.exit")
      }
      input.setAttribute("aria-label", text("measure.numbers"))
      atomNumbers.nextElementSibling.textContent = text("measure.atom_numbers")
      angleNumbers.nextElementSibling.textContent = text("measure.angle_numbers")
      submit.textContent = text("measure.by_number")
      periodic.hidden = !scene.measurementCell?.basis
      periodic.querySelector("span").textContent = text("measure.mic")
      periodic.title = text("measure.mic_hint")
      undo.textContent = text("measure.undo")
      clear.textContent = text("measure.clear")
      // onRender refreshes the scene and the apply button together.
      update("", false)
    },
    pick(row) {
      if (rows.length === count()) resetDraft()
      if (rows.includes(row)) return update(text("measure.duplicate"))
      rows.push(row)
      finish()
      input.value = ""
      update()
    },
    specs() { return measurementSpecs(records, atomNumbers.checked, angleNumbers.checked) },
    marks(view, projected, width, height, exporting = false, snapshot = null) {
      const entries = (snapshot ?? records).filter(r => r.shown && r.current)
        .map(r => ({...r,active:!exporting && r.id === activeId,
          atomNumbers:snapshot ? r.atomNumbers : (r.keys.length === 3 ? angleNumbers.checked : atomNumbers.checked)}))
      if (!exporting && mode && rows.length && !activeId) entries.push({current,rows,active:true})
      return measurementMarks(entries,view,projected,width,height,scene.symbols)
    },
  }
}
