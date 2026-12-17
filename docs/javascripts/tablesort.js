function parseMetric(item) {
  const raw = String(item ?? "")
    .replace(/\u00a0/g, " ")
    .trim();
  if (
    raw === "" ||
    raw === "—" ||
    raw === "–" ||
    raw === "−" ||
    raw === "-"
  ) {
    return NaN;
  }
  const n = parseFloat(raw.replace(/%/g, "").replace(/,/g, ""));
  return Number.isFinite(n) ? n : NaN;
}

function isMetric(item) {
  const raw = String(item ?? "").trim();
  if (raw === "—" || raw === "–" || raw === "−") return true;
  return /^[+-]?\d+(\.\d+)?%?$/.test(raw.replace(/,/g, ""));
}

function compareMetric(a, b) {
  const na = parseMetric(a);
  const nb = parseMetric(b);
  const va = Number.isNaN(na) ? Number.NEGATIVE_INFINITY : na;
  const vb = Number.isNaN(nb) ? Number.NEGATIVE_INFINITY : nb;
  return vb - va;
}

// Epoch rows carry conditional rates computed from the original evaluation summary.
function addRateSwitch(table, labels, controls, onChange) {
  const first = labels.indexOf("pos-1");
  if (first < 0 || !Array.from({length: 7}, (_, i) => labels[first + i] === `pos-${i + 1}`).every(Boolean)) return false;
  const estimate = table.closest(".estimate-position-rates");
  const entries = [];
  for (const row of table.tBodies[0].rows) {
    const rates = row.cells[0].dataset.conditional?.split(" ");
    if (!estimate && rates?.length !== 7) return false;
    let previous = 100;
    for (let i = 0; i < 7; i++) {
      const cell = row.cells[first + i];
      const cumulative = cell.textContent;
      let conditional = rates?.[i];
      if (conditional === undefined) {
        const value = /^\d+(?:\.\d+)?%$/.test(cumulative.trim()) ? parseFloat(cumulative) : NaN;
        conditional = previous > 0 && Number.isFinite(value)
          ? (100 * value / previous).toFixed(2) + "%" : "—";
        previous = value;
      }
      entries.push({ cell, cumulative, conditional });
    }
  }
  const group = document.createElement("div");
  group.className = "position-rate-switch";
  group.setAttribute("role", "group");
  group.setAttribute("aria-label", "位置接受率显示方式");
  for (const [mode, label] of [["cumulative", "累计接受率"], ["conditional", "条件接受率"]]) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    if (estimate && mode === "conditional") {
      button.title = "按表中已舍入的累计接受率估算";
      button.setAttribute("aria-label", "条件接受率（按表中累计值估算）");
    }
    button.dataset.mode = mode;
    button.setAttribute("aria-pressed", String(mode === "cumulative"));
    button.addEventListener("click", () => {
      if (button.getAttribute("aria-pressed") === "true") return;
      const panel = table.closest(".position-view");
      (panel || document).querySelectorAll(".table-sort-controls .position-rate-switch").forEach(peer => {
        if (peer.closest(".position-view") !== panel) return;
        peer.dispatchEvent(new CustomEvent("ratechange", { detail: mode }));
      });
    });
    group.append(button);
  }
  group.addEventListener("ratechange", ({ detail: mode }) => {
    entries.forEach(entry => { entry.cell.textContent = entry[mode]; });
    for (const button of group.children) {
      button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
    }
    onChange(first);
  });
  controls.append(group);
  return true;
}

// Each selected header is a sort key, in the order it was selected.
// Cycling a key's direction keeps its priority; removing it promotes later keys.
function enableMultiSort(table) {
  if (table.dataset.multiSortReady === "true" || !table.tHead) return;
  table.dataset.multiSortReady = "true";
  const wrapper = table.closest(".js-multisort");
  const headers = Array.from(table.tHead.rows[table.tHead.rows.length - 1].cells);
  const collator = new Intl.Collator(document.documentElement.lang || "zh", {
    numeric: true, sensitivity: "base",
  });
  let keys = [];
  let baseRows = Array.from(table.tBodies, (body) => Array.from(body.rows));
  const controls = document.createElement("div");
  controls.className = "table-sort-controls";
  controls.hidden = true;
  const status = document.createElement("span");
  status.className = "table-sort-status";
  status.setAttribute("aria-live", "polite");
  const reset = document.createElement("button");
  reset.type = "button";
  reset.className = "table-sort-reset";
  reset.textContent = "清除排序";
  controls.append(status, reset);
  wrapper.prepend(controls);

  const labels = headers.map((header) => header.textContent.trim());
  const buttons = headers.map((header, column) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "table-sort-header";
    while (header.firstChild) button.append(header.firstChild);
    const badge = document.createElement("span");
    badge.className = "table-sort-badge";
    badge.setAttribute("aria-hidden", "true");
    badge.hidden = true;
    button.append(badge);
    header.append(button);
    button.addEventListener("click", () => {
      if (table.dataset.rowDragging === "true") return;
      const index = keys.findIndex((key) => key.column === column);
      if (index === -1) {
        keys.push({ column, direction: "ascending" });
      } else if (keys[index].direction === "ascending") {
        keys[index].direction = "descending";
      } else {
        keys.splice(index, 1);
      }
      applySort();
    });
    return { button, badge };
  });

  const updateHeaders = (manual = false) => {
    headers.forEach((header, column) => {
      const priority = keys.findIndex((key) => key.column === column);
      const { button, badge } = buttons[column];
      header.removeAttribute("aria-sort");
      badge.hidden = priority === -1;
      if (priority === -1) {
        delete header.dataset.sortPriority;
        delete header.dataset.sortDirection;
        button.setAttribute("aria-label", `${labels[column]}，未排序；点击设为升序`);
      } else {
        const key = keys[priority];
        const ascending = key.direction === "ascending";
        header.dataset.sortPriority = String(priority + 1);
        header.dataset.sortDirection = key.direction;
        // aria-sort belongs to the primary column; badges show all priorities.
        if (priority === 0) header.setAttribute("aria-sort", key.direction);
        badge.textContent = `${priority + 1} ${ascending ? "↑" : "↓"}`;
        button.setAttribute("aria-label", `${labels[column]}，${ascending ? "升序" : "降序"}，第 ${priority + 1} 优先级；点击${ascending ? "切换为降序" : "取消排序"}`);
      }
      button.title = button.getAttribute("aria-label");
    });
    controls.hidden = !wrapper.classList.contains("has-table-copy") && !hasRateSwitch && keys.length === 0 && !manual;
    reset.hidden = hasRateSwitch && keys.length === 0;
    reset.disabled = keys.length === 0;
    status.textContent = keys.map((key, index) =>
      `${index + 1}. ${labels[key.column]} ${key.direction === "ascending" ? "↑" : "↓"}`
    ).join(" → ") || (manual ? "手动顺序" : "");
  };
  const missing = (value) => /^(?:[—–−-])?$/.test(value.trim());
  const compareValues = (left, right, direction) => {
    const leftMissing = missing(left);
    const rightMissing = missing(right);
    // Missing measurements stay at the end in either direction.
    if (leftMissing || rightMissing) return Number(leftMissing) - Number(rightMissing);
    const comparison = isMetric(left) && isMetric(right)
      ? parseMetric(left) - parseMetric(right) : collator.compare(left, right);
    return direction === "ascending" ? comparison : -comparison;
  };
  const applySort = () => {
    Array.from(table.tBodies).forEach((body, bodyIndex) => {
      const original = baseRows[bodyIndex];
      const order = new Map(original.map((row, index) => [row, index]));
      const rows = Array.from(body.rows).sort((left, right) => {
        for (const key of keys) {
          const value = (row) => String(row.cells[key.column]?.dataset.sort ||
            row.cells[key.column]?.textContent || "").trim();
          const comparison = compareValues(value(left), value(right), key.direction);
          if (comparison) return comparison;
        }
        return order.get(left) - order.get(right);
      });
      rows.forEach((row) => body.append(row));
    });
    updateHeaders();
  };
  const hasRateSwitch = addRateSwitch(table, labels, controls, first => {
    if (keys.some(key => key.column >= first && key.column < first + 7)) applySort();
  });
  if (hasRateSwitch) wrapper.classList.add("has-position-rates");
  reset.addEventListener("click", () => {
    if (table.dataset.rowDragging === "true") return;
    keys = [];
    applySort();
  });
  table.addEventListener("roworderchange", () => {
    keys = [];
    baseRows = Array.from(table.tBodies, (body) => Array.from(body.rows));
    updateHeaders(true);
  });
  updateHeaders();
}

// Opt-in row ordering; handles stay inside the first cell so column sorting
// and the table's numeric alignment keep their original column indexes.
function enableRowReorder(table) {
  if (table.dataset.rowReorderReady === "true") return;
  table.dataset.rowReorderReady = "true";

  const clearSort = () => {
    table.dispatchEvent(new Event("roworderchange"));
    table.querySelectorAll("th[aria-sort]").forEach((header) => {
      header.removeAttribute("aria-sort");
    });
  };

  Array.from(table.tBodies).forEach((body) => {
    Array.from(body.rows).forEach((row) => {
      if (!row.cells.length) return;
      const handle = document.createElement("button");
      handle.type = "button";
      handle.className = "table-row-handle";
      const label = Array.from(row.cells).slice(0, 4)
        .map((cell) => cell.textContent.trim()).join("，");
      handle.setAttribute("aria-label", `移动行：${label}`);
      handle.title = "拖动调整行顺序；Esc 取消；也可用上下方向键移动";
      row.cells[0].prepend(handle);

      handle.addEventListener("keydown", (event) => {
        if (table.dataset.rowDragging === "true") return;
        if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
        event.preventDefault();
        const neighbor = event.key === "ArrowUp"
          ? row.previousElementSibling : row.nextElementSibling;
        if (!neighbor) return;
        body.insertBefore(row, event.key === "ArrowUp"
          ? neighbor : neighbor.nextElementSibling);
        clearSort();
        handle.focus({ preventScroll: true });
      });

      handle.addEventListener("pointerdown", (event) => {
        if (event.button !== 0 || !event.isPrimary ||
            table.dataset.rowDragging === "true") return;
        table.dataset.rowDragging = "true";
        event.preventDefault();
        const pointerId = event.pointerId;
        const startX = event.clientX;
        const startY = event.clientY;
        const originalRows = Array.from(body.rows);
        const wrapper = table.closest(".js-row-reorder");
        const reducedMotion = window.matchMedia(
          "(prefers-reduced-motion: reduce)"
        ).matches;
        const animations = new Map();
        let preview = null;
        let previewLeft = 0;
        let pointerOffset = 0;
        let lastX = startX;
        let lastY = startY;
        let scrollFrame = 0;
        let changed = false;
        let finished = false;
        handle.focus({ preventScroll: true });
        table.setPointerCapture(pointerId);

        // Use layout positions, excluding the temporary slide animation.
        const layoutTop = (item) => {
          const transform = getComputedStyle(item).transform;
          const offset = transform === "none" ? 0
            : new DOMMatrixReadOnly(transform).m42;
          return item.getBoundingClientRect().top - offset;
        };
        const startPreview = () => {
          const bounds = row.getBoundingClientRect();
          const clip = wrapper.getBoundingClientRect();
          previewLeft = Math.max(bounds.left, clip.left);
          pointerOffset = startY - bounds.top;
          preview = document.createElement("div");
          preview.className = "md-typeset table-row-preview";
          preview.setAttribute("aria-hidden", "true");
          preview.style.width = `${Math.min(bounds.right, clip.right) - previewLeft}px`;
          preview.style.font = getComputedStyle(table).font;
          const frame = document.createElement("div");
          frame.className = wrapper.className;
          const cloneTable = table.cloneNode(false);
          cloneTable.removeAttribute("id");
          cloneTable.style.width = `${bounds.width}px`;
          cloneTable.style.marginLeft = `${bounds.left - previewLeft}px`;
          const cloneBody = document.createElement("tbody");
          const cloneRow = row.cloneNode(true);
          cloneRow.querySelectorAll("[id]").forEach((item) => item.removeAttribute("id"));
          cloneRow.querySelectorAll("button, a, input").forEach((item) => {
            item.setAttribute("tabindex", "-1");
          });
          Array.from(cloneRow.cells).forEach((cell, index) => {
            const width = `${row.cells[index].getBoundingClientRect().width}px`;
            cell.style.width = width;
            cell.style.minWidth = width;
            cell.style.maxWidth = width;
            cell.style.boxSizing = "border-box";
          });
          cloneBody.append(cloneRow);
          cloneTable.append(cloneBody);
          frame.append(cloneTable);
          preview.append(frame);
          document.body.append(preview);
          row.classList.add("table-row-placeholder");
          wrapper.classList.add("table-reordering");
        };
        const positionPreview = () => {
          preview.style.transform = `translate3d(${previewLeft + lastX - startX}px, ${lastY - pointerOffset}px, 0)`;
        };
        const updateSlot = () => {
          const candidates = Array.from(body.rows).filter((item) => item !== row);
          const reference = candidates.find((item) =>
            lastY < layoutTop(item) + item.getBoundingClientRect().height / 2
          ) || null;
          if (reference === row.nextElementSibling) return;
          const positions = new Map(candidates.map((item) => [item, item.getBoundingClientRect().top]));
          animations.forEach((animation) => animation.cancel());
          animations.clear();
          body.insertBefore(row, reference);
          changed = true;
          if (!reducedMotion) {
            candidates.forEach((item) => {
              const delta = positions.get(item) - item.getBoundingClientRect().top;
              if (Math.abs(delta) < 1) return;
              animations.set(item, item.animate([
                { transform: `translateY(${delta}px)` },
                { transform: "translateY(0)" },
              ], { duration: 160, easing: "ease-out" }));
            });
          }
        };
        const autoScroll = () => {
          if (finished) return;
          const edge = 48;
          const viewportHeight = document.documentElement.clientHeight;
          const speed = lastY < edge ? -Math.min(12, (edge - lastY) / 3)
            : lastY > viewportHeight - edge
              ? Math.min(12, (lastY - viewportHeight + edge) / 3) : 0;
          if (speed) {
            window.scrollBy(0, speed);
            updateSlot();
          }
          scrollFrame = requestAnimationFrame(autoScroll);
        };
        const move = (nextEvent) => {
          if (nextEvent.pointerId !== pointerId || finished) return;
          lastX = nextEvent.clientX;
          lastY = nextEvent.clientY;
          if (!preview) {
            if (Math.hypot(lastX - startX, lastY - startY) < 4) return;
            startPreview();
            scrollFrame = requestAnimationFrame(autoScroll);
          }
          positionPreview();
          updateSlot();
        };
        const finish = (endEvent) => {
          if (endEvent.pointerId !== pointerId || finished) return;
          finished = true;
          cancelAnimationFrame(scrollFrame);
          table.removeEventListener("pointermove", move);
          table.removeEventListener("pointerup", finish);
          table.removeEventListener("pointercancel", finish);
          table.removeEventListener("lostpointercapture", finish);
          document.removeEventListener("keydown", escape);
          const cancelled = endEvent.type !== "pointerup";
          if (cancelled) {
            originalRows.forEach((originalRow) => body.append(originalRow));
          } else if (changed) {
            clearSort();
          }
          if (table.hasPointerCapture(pointerId)) {
            table.releasePointerCapture(pointerId);
          }
          const cleanup = () => {
            table.dataset.rowDragging = "false";
            animations.forEach((animation) => animation.cancel());
            preview?.remove();
            row.classList.remove("table-row-placeholder");
            wrapper.classList.remove("table-reordering");
            handle.focus({ preventScroll: true });
          };
          if (preview && !cancelled && !reducedMotion) {
            const landing = row.getBoundingClientRect();
            preview.animate([
              { transform: preview.style.transform },
              { transform: `translate3d(${previewLeft}px, ${landing.top}px, 0)`, opacity: 0.5 },
            ], { duration: 120, easing: "ease-out", fill: "forwards" })
              .finished.then(cleanup, cleanup);
          } else {
            cleanup();
          }
        };
        const escape = (keyEvent) => {
          if (keyEvent.key !== "Escape") return;
          keyEvent.preventDefault();
          finish({ pointerId, type: "pointercancel" });
        };
        table.addEventListener("pointermove", move);
        table.addEventListener("pointerup", finish);
        table.addEventListener("pointercancel", finish);
        table.addEventListener("lostpointercapture", finish);
        document.addEventListener("keydown", escape);
      });
    });
  });
}

function enableTableCopy(figure) {
  const table = figure.querySelector("table");
  if (!table || figure.querySelector(".table-copy")) return;
  const button = document.createElement("button");
  button.className = "table-copy";
  button.type = "button";
  button.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path/></svg>';
  const icon = button.querySelector("path");
  const copyPath = "M8 15H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v3 M10 8h9a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2h-9a2 2 0 0 1-2-2v-9a2 2 0 0 1 2-2Z";
  const show = (label, path) => {
    button.title = label;
    button.setAttribute("aria-label", label);
    icon.setAttribute("d", path);
  };
  show("复制表格", copyPath);
  let timer;
  button.addEventListener("click", async () => {
    const text = Array.from(table.rows, row => Array.from(row.cells, cell => {
      const copy = cell.cloneNode(true);
      copy.querySelectorAll(".table-row-handle, .table-sort-badge").forEach(el => el.remove());
      return copy.textContent.trim().replace(/\s+/g, " ");
    }).join("\t")).join("\n");
    try {
      await navigator.clipboard.writeText(text);
      show("已复制", "m4 12 5 5L20 6");
    } catch {
      show("复制失败", "M12 4v10m0 4v1");
    }
    clearTimeout(timer);
    timer = setTimeout(() => show("复制表格", copyPath), 1800);
  });
  const controls = figure.querySelector(".table-sort-controls");
  if (controls) {
    controls.append(button);
    controls.hidden = false;
    controls.parentElement.classList.add("has-table-copy");
  } else {
    figure.prepend(button);
  }
}

function updateCount(button, selected, total) {
  button.querySelector("span").textContent = selected;
  button.title = "已选 " + selected + " / " + total;
}

// The top layer keeps the menu clear of the rounded table's clipping boundary.
function bindMalPicker(button, panel) {
  button.setAttribute("aria-controls", panel.id);
  if (!panel.showPopover) {
    button.addEventListener("click", () => {
      panel.hidden = !panel.hidden;
      button.setAttribute("aria-expanded", String(!panel.hidden));
    });
    return;
  }
  panel.popover = "auto";
  panel.hidden = false;
  button.popoverTargetElement = panel;
  function position() {
    const rect = button.getBoundingClientRect();
    const width = document.documentElement.clientWidth;
    const below = innerHeight - rect.bottom - 16;
    const above = rect.top - 16;
    const up = below < Math.min(panel.scrollHeight, 360) && above > below;
    panel.style.maxHeight = Math.min(360, up ? above : below) + "px";
    panel.style.left = Math.max(10, Math.min(rect.left, width - panel.offsetWidth - 10)) + "px";
    panel.style.top = (up ? rect.top - panel.offsetHeight - 6 : rect.bottom + 6) + "px";
  }
  panel.addEventListener("beforetoggle", event => {
    const open = event.newState === "open";
    button.setAttribute("aria-expanded", String(open));
    if (open) {
      requestAnimationFrame(position);
      window.addEventListener("resize", position);
      document.addEventListener("scroll", position, true);
    } else {
      window.removeEventListener("resize", position);
      document.removeEventListener("scroll", position, true);
    }
  });
}

function makeOptions(panel, names, defaults, render, reset) {
  const options = panel.querySelector(".mal-options");
  const inputs = new Map();
  for (const name of names) {
    const label = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = defaults.has(name);
    inputs.set(name, box);
    label.append(box, /^\d+$/.test(name) ? "Epoch " + name : name);
    options.append(label);
  }
  options.addEventListener("change", render);
  panel.querySelectorAll("[data-action]").forEach(actionButton => {
    actionButton.addEventListener("click", () => {
      const action = actionButton.dataset.action;
      if (action === "reset") reset?.();
      for (const [name, box] of inputs) {
        box.checked = action === "all" || (action === "reset" && defaults.has(name));
      }
      render();
    });
  });
  return inputs;
}

// Keep the Markdown tables as the no-JS fallback and as pristine sources for filtering.
function buildPositionView(summary, benchmarks, models, methods, renderMal) {
  const panel = document.createElement("section");
  panel.className = "position-view";
  panel.id = summary.id + "-positions";
  panel.tabIndex = -1;
  panel.innerHTML = `
    <div class="mal-controls">
      <label>评测集 <select></select></label>
      <button type="button" class="mal-toggle" aria-expanded="false">对比方法</button>
      <div class="position-rate-switch" role="group" aria-label="采样设置">
        <button type="button" data-setting="0-greedy">T = 0 Greedy</button>
        <button type="button" data-setting="1-greedy">T = 1 Greedy</button>
        <button type="button" data-setting="1-probabilistic">T = 1 Probabilistic</button>
      </div>
    </div>
    <div class="mal-picker" hidden>
      <button type="button" data-action="all">全选</button>
      <button type="button" data-action="none">清空</button>
      <div class="mal-options" role="group" aria-label="逐位置对比方法"></div>
    </div>
    <div class="position-results"></div>`;
  const select = panel.querySelector("select");
  const label = summary.querySelector(".mal-toggle").textContent;
  panel.querySelector(".mal-toggle").textContent = label;
  panel.querySelector(".mal-options").setAttribute("aria-label", label);
  const buttons = panel.querySelectorAll("[data-setting]");
  const toggle = panel.querySelector(".mal-toggle");
  const picker = panel.querySelector(".mal-picker");
  const results = panel.querySelector(".position-results");
  toggle.append(document.createElement("span"));
  const boxes = makeOptions(picker, models, models, render);
  picker.id = panel.id + "-picker";
  bindMalPicker(toggle, picker);
  let setting = "0-greedy";
  let mode = "cumulative";
  panel.addEventListener("click", event => {
    const rate = event.target.closest("[data-mode]");
    if (rate) mode = rate.dataset.mode;
  });
  for (const item of benchmarks) {
    select.add(new Option(item.name, item.heading.id));
    if (item.heading.id.endsWith("-regen") && item.heading.nextElementSibling.matches("p")) {
      item.note = item.heading.nextElementSibling;
      item.note.remove();
    }
    item.heading.remove();
    for (const figure of item.figures.values()) figure.closest("details")?.remove();
  }
  const frame = document.createElement("div");
  frame.className = "mal-summary mal-tabs";
  const tabs = document.createElement("div");
  tabs.className = "mal-tablist";
  tabs.setAttribute("role", "tablist");
  tabs.setAttribute("aria-label", "评测结果");
  summary.before(frame);
  frame.append(tabs, summary, panel);
  summary.classList.remove("mal-summary");
  const views = [summary, panel];
  const labels = ["MAL 对比", "逐位置接受率"];
  const controls = views.map((view, i) => {
    const tab = document.createElement("button");
    tab.type = "button";
    tab.id = view.id + "-tab";
    tab.textContent = labels[i];
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-controls", view.id);
    view.setAttribute("role", "tabpanel");
    view.setAttribute("aria-labelledby", tab.id);
    tabs.append(tab);
    tab.addEventListener("click", () => activate(i));
    tab.addEventListener("keydown", event => {
      const next = { ArrowLeft: 1 - i, ArrowRight: 1 - i, Home: 0, End: 1 }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      controls[next].focus();
      activate(next);
    });
    return tab;
  });

  function activate(index) {
    if (!views[index].hidden) return;
    if (index === 1) {
      for (const [name, box] of boxes) box.checked = methods.get(name).checked;
      setting = summary.querySelector('[data-setting][aria-pressed="true"]').dataset.setting;
      render();
    } else {
      // Keep the baseline pinned and retain the last supported sampling setting.
      for (const [name, box] of methods) box.checked = box.disabled || boxes.get(name).checked;
      const match = summary.querySelector('[data-setting="' + setting + '"]');
      if (match) match.click();
      else renderMal();
    }
    views.forEach((view, i) => {
      view.hidden = i !== index;
      controls[i].tabIndex = i === index ? 0 : -1;
      controls[i].setAttribute("aria-selected", String(i === index));
    });
  }
  panel.hidden = true;
  controls[0].setAttribute("aria-selected", "true");
  controls[1].setAttribute("aria-selected", "false");
  controls[1].tabIndex = -1;
  select.addEventListener("change", render);
  for (const button of buttons) button.addEventListener("click", () => {
    setting = button.dataset.setting;
    render();
  });

  function render() {
    const item = benchmarks[select.selectedIndex];
    if (!item.figures.has(setting)) setting = item.figures.keys().next().value;
    for (const button of buttons) {
      button.disabled = !item.figures.has(button.dataset.setting);
      button.setAttribute("aria-pressed", String(button.dataset.setting === setting));
    }
    const figure = item.figures.get(setting).cloneNode(true);
    const table = figure.querySelector("table");
    const available = new Set();
    for (const row of Array.from(table.tBodies[0].rows)) {
      const model = row.cells[0].textContent.trim();
      available.add(model);
      if (!boxes.get(model).checked) row.remove();
    }
    for (const [name, box] of boxes) box.parentElement.hidden = !available.has(name);
    updateCount(toggle, table.tBodies[0].rows.length, available.size);
    if (!table.tBodies[0].rows.length) {
      results.textContent = "请在「" + label + "」中勾选要显示的项。";
      return;
    }
    // T, top-p, top-k and draft sampling are shared by every row.
    for (const row of table.rows) for (let i = 4; i >= 1; i--) row.deleteCell(i);
    figure.querySelector("figcaption")?.remove();
    results.replaceChildren(figure);
    if (item.note) results.append(item.note);
    enableMultiSort(table);
    enableRowReorder(table);
    enableTableCopy(figure);
    figure.querySelector(".position-rate-switch")?.dispatchEvent(new CustomEvent("ratechange", { detail: mode }));
  }

  function show(item, method, ...selected) {
    select.value = item.heading.id;
    activate(1);
    if (method) setting = method;
    for (const model of selected) boxes.get(model).checked = true;
    render();
    panel.focus({ preventScroll: true });
    frame.scrollIntoView({ block: "start" });
  }
  function followHash() {
    if (!panel.isConnected) return window.removeEventListener("hashchange", followHash);
    const item = benchmarks.find(entry => entry.heading.id === location.hash.slice(1));
    if (item) show(item);
  }
  window.addEventListener("hashchange", followHash);
  followHash();
  return show;
}

// Compute Overall only for sections without a published aggregate (§4.1).
function addOverall(summary, benchmarks, models) {
  const tasks = summary.dataset.overall.split(" ")
    .map(id => benchmarks.find(item => item.heading.id === id));
  if (tasks.some(task => !task)) return;
  const heading = document.createElement("p");
  heading.id = summary.id.replace(/-mal$/, "-overall");
  const overall = { name: "Overall", heading, results: new Map(), figures: new Map() };
  for (const [setting, source] of tasks[0].figures) {
    if (!tasks.every(task => task.figures.has(setting))) continue;
    const figure = source.cloneNode(true);
    const table = figure.querySelector("table");
    // MIT and MOT are dataset-specific.
    table.tHead.rows[0].deleteCell(-1);
    table.tHead.rows[0].deleteCell(-1);
    const body = table.tBodies[0];
    body.replaceChildren();
    const records = new Map();
    for (const model of models) {
      const rows = tasks.map(task => task.results.get(setting)?.get(model));
      if (!rows.every(entry => entry && Number.isFinite(entry.MAL))) continue;
      const mean = fn => rows.reduce((sum, entry) => sum + fn(entry), 0) / rows.length;
      const MAL = mean(entry => entry.MAL);
      const row = rows[0].row.cloneNode(true);
      row.deleteCell(-1);
      row.deleteCell(-1);
      row.cells[5].textContent = MAL.toFixed(Math.max(3, Number(summary.dataset.digits)));
      const rates = [];
      let previous = 100;
      for (let i = 6; i <= 12; i++) {
        const value = mean(entry => parseMetric(entry.row.cells[i].textContent));
        row.cells[i].textContent = value.toFixed(2) + "%";
        rates.push(previous ? (100 * value / previous).toFixed(2) + "%" : "—");
        previous = value;
      }
      row.cells[0].dataset.conditional = rates.join(" ");
      body.append(row);
      records.set(model, { MAL });
    }
    overall.results.set(setting, records);
    overall.figures.set(setting, figure);
  }
  if (overall.figures.size) benchmarks.unshift(overall);
}

// Capture values before sorting controls and drag handles modify the source tables.
function buildMalSummary(summary) {
  const select = summary.querySelector("select");
  if (select.options.length) return;
  const models = new Set();
  const benchmarks = [];
  for (let node = summary.nextElementSibling; node && !node.matches("h1,h2,h3,h4"); node = node.nextElementSibling) {
    if (node.matches(".dspark-subheading")) {
      benchmarks.push({ name: node.textContent.trim(), heading: node, results: new Map(), figures: new Map() });
    }
    if (!benchmarks.length || !node.matches("details.dspark-temperature")) continue;
    const { results, figures } = benchmarks.at(-1);
    for (const table of node.querySelectorAll(".dspark-sampling table")) {
      // cjk-spacing.js replaces spaces between Latin and Chinese text with U+200B.
      const labels = Array.from(table.tHead.rows[0].cells, th => th.textContent.replace(/[\s\u200b]/g, ""));
      for (const row of table.tBodies[0].rows) {
        const read = key => row.cells[labels.indexOf(key)]?.textContent.trim();
        const model = read(labels[0]);
        const setting = Number(read("T")) + "-" + read("Draft采样");
        if (!model) continue;
        figures.set(setting, table.closest("figure"));
        models.add(model);
        if (!results.has(setting)) results.set(setting, new Map());
        results.get(setting).set(model, {
          row, MAL: parseMetric(read("MAL")),
          "MALᵣ": parseMetric(read("MALᵣ")),
        });
      }
    }
  }
  if (models.size < 2 || benchmarks.some(item => !item.figures.size)) return;
  if (summary.dataset.overall) addOverall(summary, benchmarks, models);
  const displayName = name => summary.dataset.axis ? summary.dataset.axis + " " + name : name;
  for (const model of models) select.add(new Option(displayName(model), model));
  if (models.has(summary.dataset.baseline)) select.value = summary.dataset.baseline;

  const table = summary.querySelector("table");
  const digits = Number(summary.dataset.digits || 3);
  const maxDigits = summary.dataset.overall ? Math.max(3, digits) : digits;
  table.style.setProperty("--mal-width", (maxDigits + 1.65) + "ch");
  const toggle = summary.querySelector(".mal-toggle");
  const picker = summary.querySelector(".mal-picker");
  const datasetToggle = summary.querySelector(".mal-datasets");
  const datasetPicker = picker.cloneNode(true);
  picker.after(datasetPicker);
  datasetPicker.querySelector(".mal-options").setAttribute("aria-label", "选择评测集");
  datasetPicker.querySelector('[data-action="reset"]').remove();

  function setupPicker(button, panel, id, names, defaults, reset) {
    button.append(document.createElement("span"));
    panel.id = summary.id + "-" + id;
    bindMalPicker(button, panel);
    return makeOptions(panel, names, defaults, render, reset);
  }

  const baseline = select.value;
  let previous = baseline;
  const defaults = new Set(summary.dataset.compare?.split("|") ?? models);
  const boxes = setupPicker(toggle, picker, "methods", models, defaults, () => {
    select.value = baseline;
  });
  const names = new Set(benchmarks.map(item => item.name));
  const datasets = setupPicker(datasetToggle, datasetPicker, "datasets", names, names);

  function render() {
    const setting = summary.querySelector('[data-setting][aria-pressed="true"]').dataset.setting;
    const metric = summary.querySelector('[data-metric][aria-pressed="true"]')?.dataset.metric ?? "MAL";
    previous = select.value;
    const columns = [select.value];
    for (const [model, box] of boxes) {
      box.disabled = model === select.value;
      if (box.disabled) box.checked = true;
      else if (box.checked) columns.push(model);
    }
    updateCount(toggle, columns.length - 1, models.size - 1);
    const head = table.tHead.rows[0];
    head.replaceChildren();
    for (const name of ["评测集", ...columns.map(displayName)]) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = name;
      head.append(th);
    }
    const body = table.tBodies[0];
    body.replaceChildren();
    const visible = benchmarks.filter(item => datasets.get(item.name).checked);
    updateCount(datasetToggle, visible.length, benchmarks.length);
    if (!visible.length) {
      const empty = body.insertRow().insertCell();
      empty.colSpan = columns.length + 1;
      empty.textContent = "请在「评测集」中勾选要显示的行。";
    }
    for (const item of visible) {
      const { name, results } = item;
      const row = body.insertRow();
      const label = document.createElement("th");
      label.scope = "row";
      label.textContent = name;
      if (name === "Overall") {
        row.classList.add("mal-overall");
        label.title = "五项基准的等权平均，不随评测集筛选变化";
      }
      row.append(label);
      const records = results.get(setting);
      const values = columns.map(model => records?.get(model)?.[metric]);
      const base = values[0];
      const best = Math.max(...values.filter(Number.isFinite));
      values.forEach((value, i) => {
        const cell = row.insertCell();
        if (!Number.isFinite(value)) {
          cell.textContent = "—";
          return;
        }
        if (value === best) cell.classList.add("mal-best");
        const button = document.createElement("button");
        button.type = "button";
        const precision = name === "Overall" ? maxDigits : digits;
        button.textContent = value.toFixed(precision);
        if (i > 0 && base > 0) {
          const delta = Number((100 * (value - base) / base).toFixed(2));
          const change = document.createElement("span");
          const sign = delta > 0 ? "+" : delta < 0 ? "−" : "";
          change.textContent = "(" + sign + Math.abs(delta).toFixed(2) + "%)";
          if (delta > 0) cell.classList.add("mal-gain");
          button.append(change);
          // Symmetric scale in percentage points, approaching 24% tint for large changes.
          const tint = 24 * (1 - Math.exp(-Math.abs(delta) / 9));
          cell.style.setProperty("--mal-tint", tint.toFixed(2) + "%");
          if (delta < 0) cell.classList.add("mal-loss");
        }
        button.title = name + " · " + displayName(columns[i]) + " · " + metric + " " + value.toFixed(precision) + " · 查看原表";
        button.addEventListener("click", () => {
          showPositions(item, setting, columns[i], columns[0]);
        });
        cell.append(button);
      });
    }
  }
  // Swap the baseline with a selected method, keeping the number of columns stable.
  select.addEventListener("change", () => {
    boxes.get(previous).checked = boxes.get(select.value).checked;
    render();
  });
  summary.querySelectorAll(".mal-controls .position-rate-switch button").forEach(button => {
    button.addEventListener("click", () => {
      for (const peer of button.parentElement.querySelectorAll("button")) {
        peer.setAttribute("aria-pressed", String(peer === button));
      }
      render();
    });
  });
  render();
  summary.hidden = false;
  const showPositions = buildPositionView(summary, benchmarks, models, boxes, render);
}

// Each benchmark panel supplies one row per (concurrency, model).
function enableInferenceResults(group, panels, names) {
  const models = new Set();
  const data = panels.map(panel => {
    const rows = new Map();
    for (const row of panel.querySelectorAll("tbody tr")) {
      const [count, model, ...metrics] = Array.from(row.cells, c => c.textContent.trim());
      models.add(model);
      if (!rows.has(+count)) rows.set(+count, new Map());
      rows.get(+count).set(model, metrics.map(Number));
    }
    return rows;
  });
  // Column order follows the Markdown source.
  const metrics = [
    { name: "TPS", unit: "tok/s", digits: 2 },
    { name: "TTFT", unit: "ms", digits: 2, lower: true },
    { name: "TPOT", unit: "ms", digits: 3, lower: true },
    { name: "ITL P95", unit: "ms", digits: 2, lower: true },
    { name: "E2EL", unit: "ms", digits: 2, lower: true },
    { name: "MAL", digits: 3 },
  ];
  // Keep the same benchmark weights for every model and concurrency.
  const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
  const overall = new Map();
  for (const count of new Set(data.flatMap(rows => [...rows.keys()]))) {
    const records = new Map();
    for (const model of models) {
      records.set(model, metrics.map((_, k) =>
        mean(data.map(rows => rows.get(count)?.get(model)?.[k]))));
    }
    overall.set(count, records);
  }
  const frame = document.createElement("div");
  frame.className = "mal-summary perf";
  frame.innerHTML = `
    <div class="mal-controls">
      <label>Baseline <select></select></label>
      <button class="mal-toggle" aria-expanded="false">对比方法 <span></span></button>
      <label>评测集 <select></select></label>
      <div class="position-rate-switch" role="group" aria-label="显示方式">
        <button>Table</button><button>Chart</button>
      </div>
    </div>
    <div class="mal-picker" hidden>
      <button data-action="all">全选</button><button data-action="none">清空</button>
      <div class="mal-options" role="group" aria-label="对比方法"></div>
    </div>
    <div class="mal-tablist" role="group" aria-label="图表指标" hidden></div>
    <div class="mal-scroll"></div>`;
  const [baseline, dataset] = frame.querySelectorAll("select");
  for (const model of models) baseline.add(new Option(model));
  dataset.add(new Option("Overall"));
  for (const name of names) dataset.add(new Option(name));
  const picker = frame.querySelector(".mal-picker");
  const toggle = frame.querySelector(".mal-toggle");
  picker.id = "perf-methods-" + document.querySelectorAll(".perf").length;
  bindMalPicker(toggle, picker);
  const boxes = makeOptions(picker, models, models, render);
  const viewport = frame.querySelector(".mal-scroll");
  const tabs = frame.querySelector(".mal-tablist");
  for (const metric of metrics) {
    const button = document.createElement("button");
    button.textContent = metric.name;
    tabs.append(button);
  }
  const state = [0, 0];
  const groups = [frame.querySelector(".position-rate-switch"), tabs];
  groups.forEach((buttons, i) => Array.from(buttons.children).forEach((button, j) => {
    button.onclick = () => { state[i] = j; render(); };
  }));
  let previous = baseline.value;
  baseline.onchange = () => {
    boxes.get(previous).checked = boxes.get(baseline.value).checked;
    previous = baseline.value;
    render();
  };
  dataset.onchange = render;
  function render() {
    const [chart, index] = state;
    tabs.hidden = !chart;
    groups.forEach((buttons, i) => Array.from(buttons.children).forEach((button, j) =>
      button.setAttribute("aria-pressed", String(state[i] === j))));
    const columns = [baseline.value];
    for (const [model, box] of boxes) {
      box.disabled = model === baseline.value;
      if (box.disabled) box.checked = true;
      else if (box.checked) columns.push(model);
    }
    updateCount(toggle, columns.length - 1, models.size - 1);
    const rows = dataset.selectedIndex === 0 ? overall : data[dataset.selectedIndex - 1];
    const counts = [...rows.keys()].sort((a, b) => a - b);
    viewport.replaceChildren();
    if (chart) {
      const metric = metrics[index];
      const values = counts.map(c => columns.map(m => rows.get(c).get(m)?.[index]));
      const title = metric.unit ? metric.name + " (" + metric.unit + ")" : metric.name;
      drawInferenceChart(viewport, counts, columns, values, v => v.toFixed(metric.digits), title, metric.name === "MAL");
      return;
    }
    const table = document.createElement("table");
    table.className = "mal-heatmap";
    table.setAttribute("aria-label", dataset.value + " 端到端推理性能");
    const head = table.createTHead().insertRow();
    for (const name of ["并发", "模型", ...metrics.map(m => m.name + (m.lower ? " ↓" : " ↑"))]) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = name;
      head.append(th);
    }
    metrics.forEach(({unit}, i) => {
      if (!unit) return;
      const note = document.createElement("small");
      note.textContent = unit;
      head.cells[i + 2].append(note);
    });
    for (const count of counts) {
      const body = table.createTBody();
      const records = columns.map(model => rows.get(count).get(model));
      const best = metrics.map(({lower}, k) =>
        (lower ? Math.min : Math.max)(...records.map(r => r?.[k]).filter(Number.isFinite)));
      columns.forEach((model, i) => {
        const row = body.insertRow();
        if (!i) {
          const label = document.createElement("th");
          label.scope = "rowgroup";
          label.rowSpan = columns.length;
          label.textContent = count;
          row.append(label);
        }
        const name = document.createElement("th");
        name.scope = "row";
        name.textContent = model;
        row.append(name);
        metrics.forEach(({digits, lower}, k) => {
          const cell = row.insertCell();
          const value = records[i]?.[k];
          if (!Number.isFinite(value)) { cell.textContent = "—"; return; }
          cell.textContent = value.toFixed(digits);
          if (value === best[k]) cell.classList.add("mal-best");
          const base = records[0]?.[k];
          if (!i || !(base > 0)) return;
          const ratio = rows === overall ? mean(data.map(source => {
            const pair = source.get(count);
            return pair.get(model)[k] / pair.get(baseline.value)[k];
          })) : value / base;
          if (!Number.isFinite(ratio)) return;
          const delta = Number(((ratio - 1) * 100).toFixed(2));
          const change = document.createElement("span");
          change.textContent = "(" + (delta > 0 ? "+" : delta < 0 ? "−" : "") + Math.abs(delta).toFixed(2) + "%)";
          cell.append(change);
          if (delta) cell.classList.add((lower ? delta < 0 : delta > 0) ? "mal-gain" : "mal-loss");
          cell.style.setProperty("--mal-tint", 24 * (1 - Math.exp(-Math.abs(delta) / 9)) + "%");
        });
      });
    }
    viewport.append(table);
  }
  const note = document.createElement("p");
  note.className = "perf-note";
  note.textContent = "Overall 按评测集等权平均，括号内为各评测集相对变化的平均值。";
  dataset.addEventListener("change", () => { note.hidden = dataset.selectedIndex !== 0; });
  render();
  group.replaceWith(frame, note);
}

function drawInferenceChart(view, counts, columns, values, format, title, zoom) {
  const legend = document.createElement("div");
  legend.className = "perf-legend";
  const caption = document.createElement("strong");
  caption.textContent = title;
  legend.append(caption);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 740 292");
  svg.setAttribute("aria-label", title + " 随并发数的变化");
  svg.setAttribute("role", "img");
  view.append(legend, svg);
  function add(tag, attrs, text) {
    const node = document.createElementNS(svg.namespaceURI, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    svg.append(node);
    return node;
  }
  const numbers = values.flat().filter(Number.isFinite);
  const max = Math.max(...numbers, 0);
  const min = zoom && numbers.length ? Math.min(...numbers) : 0;
  const rough = (max - min || max || 1) / 5;
  const unit = 10 ** Math.floor(Math.log10(rough));
  const step = Math.ceil(rough / unit) * unit;
  const low = Math.max(0, Math.floor(min / step) * step);
  const high = Math.max(low + step, Math.ceil(max / step) * step);
  const x = c => counts.length === 1 ? 380 : 68 + 630 * (c - counts[0]) / (counts.at(-1) - counts[0]);
  const y = n => 236 - 210 * (n - low) / (high - low);
  for (let n = low; n <= high + step / 2; n += step) {
    add("line", {x1: 68, x2: 698, y1: y(n), y2: y(n), stroke: "var(--mal-border)"});
    add("text", {x: 56, y: y(n) + 4, "text-anchor": "end"}, +n.toFixed(4));
  }
  counts.forEach(c => add("text", {x: x(c), y: 257}, c));
  add("text", {x: 383, y: 283}, "并发数");
  const colors = ["#4784bf", "#c37a35", "#269c8b", "#9874c6", "#cd6376"];
  columns.forEach((name, i) => {
    const color = colors[i % colors.length];
    const label = document.createElement("span");
    label.style.setProperty("--series", color);
    label.textContent = name + (values.some(row => Number.isFinite(row[i])) ? "" : "（暂无数据）");
    legend.append(label);
    let last;
    values.forEach((row, j) => {
      const n = row[i];
      if (!Number.isFinite(n)) { last = null; return; }
      const point = {x: x(counts[j]), y: y(n)};
      if (last) add("line", {x1: last.x, y1: last.y, x2: point.x, y2: point.y, stroke: color, "stroke-width": 2.4});
      const dot = add("circle", {cx: point.x, cy: point.y, r: 4.5, fill: color});
      const tip = document.createElementNS(svg.namespaceURI, "title");
      tip.textContent = name + " · 并发 " + counts[j] + " · " + format(n);
      dot.append(tip);
      last = point;
    });
  });
}

// Keep all sampling parameters visible when the rows have different top-p/top-k.
function enableBenchmarkSwitch(group) {
  const panels = Array.from(group.querySelectorAll(":scope > figure, :scope > .benchmark-panel"));
  const names = group.dataset.benchmarks.split("|");
  if (panels.length !== names.length || group.querySelector("select")) return;
  if (group.matches(".inference-results")) {
    return enableInferenceResults(group, panels, names);
  }
  const controls = document.createElement("div");
  controls.className = "mal-controls";
  const label = document.createElement("label");
  const select = document.createElement("select");
  names.forEach(name => select.add(new Option(name)));
  label.append("评测集", select);
  controls.append(label);
  group.classList.add("mal-summary");
  group.prepend(controls);
  function render() {
    panels.forEach((panel, i) => { panel.hidden = i !== select.selectedIndex; });
  }
  select.addEventListener("change", render);
  render();
}

document$.subscribe(() => {
  document.querySelectorAll(".benchmark-switch").forEach(enableBenchmarkSwitch);
  document.querySelectorAll(".mal-summary[data-baseline]").forEach(buildMalSummary);
  document.querySelectorAll("figure.dspark-table-figure > figcaption").forEach((caption, index) => {
    let label = caption.querySelector(".table-caption-number");
    if (!label) {
      label = document.createElement("span");
      label.className = "table-caption-number";
      caption.prepend(label);
    }
    label.textContent = `Table ${index + 1}: `;
  });
  document.querySelectorAll(".js-multisort table").forEach(enableMultiSort);
  document.querySelectorAll(".js-row-reorder table").forEach(enableRowReorder);
  document.querySelectorAll("figure.dspark-table-figure").forEach(enableTableCopy);
  if (typeof Tablesort === "undefined") return;
  if (!Tablesort._metricExtended) {
    Tablesort.extend("metric", isMetric, compareMetric);
    Tablesort._metricExtended = true;
  }
  document.querySelectorAll(".js-sortable-table table").forEach((table) => {
    if (table.closest(".js-multisort") || table.dataset.tablesortReady === "true") return;
    table.dataset.tablesortReady = "true";
    new Tablesort(table);
  });
});
