"""Streamlit Custom Components v2 (CCv2): HTML5 Drawing Canvas & Clickable Workflow Diagram."""

from __future__ import annotations

import streamlit as st

# ---------------------------------------------------------------------------
# 1. Clickable Workflow Diagram (CCv2)
# ---------------------------------------------------------------------------
_WORKFLOW_HTML = """
<div class="wf-wrap">
  <div class="wf-title">Interactive project workflow — click any stage to open that section</div>
  <div class="wf-row">
    <button type="button" class="wf-node" data-target="dataset_explorer">
      <span class="wf-step">1. DATA</span>
      <span class="wf-name">Official MNIST</span>
      <span class="wf-sub">50k / 10k / 10k split</span>
    </button>
    <span class="wf-arrow">→</span>
    <button type="button" class="wf-node" data-target="feature_comparison">
      <span class="wf-step">2. FEATURES</span>
      <span class="wf-name">Preprocessing & Rep.</span>
      <span class="wf-sub">Raw, Norm, PCA, HOG, AE</span>
    </button>
    <span class="wf-arrow">→</span>
    <button type="button" class="wf-node" data-target="classifier_comparison">
      <span class="wf-step">3. PART A</span>
      <span class="wf-name">11 Classifiers</span>
      <span class="wf-sub">Tune val · Eval test</span>
    </button>
    <span class="wf-arrow">→</span>
    <button type="button" class="wf-node" data-target="clustering_explorer">
      <span class="wf-step">4. PART B</span>
      <span class="wf-name">6 Clustering Methods</span>
      <span class="wf-sub">No labels in fit (n=5k)</span>
    </button>
    <span class="wf-arrow">→</span>
    <button type="button" class="wf-node" data-target="live_prediction">
      <span class="wf-step">5. DEMO</span>
      <span class="wf-name">Live Prediction</span>
      <span class="wf-sub">Draw · Upload · Test</span>
    </button>
    <span class="wf-arrow">→</span>
    <button type="button" class="wf-node" data-target="cluster_assignment">
      <span class="wf-step">6. CLUSTER</span>
      <span class="wf-name">Cluster Assignment</span>
      <span class="wf-sub">Exact & Approx.</span>
    </button>
    <span class="wf-arrow">→</span>
    <button type="button" class="wf-node wf-accent" data-target="findings">
      <span class="wf-step">7. SUMMARY</span>
      <span class="wf-name">Key Findings</span>
      <span class="wf-sub">Best · Errors · Limits</span>
    </button>
  </div>
</div>
"""

_WORKFLOW_CSS = """
.wf-wrap {
  font-family: var(--st-font, system-ui, -apple-system, sans-serif);
  padding: 12px 14px 14px 14px;
  border: 1px solid var(--st-border-color, #d8dee6);
  border-radius: 10px;
  background: var(--st-secondary-background-color, #f4f6f9);
}
.wf-title {
  font-size: 12px;
  font-weight: 600;
  color: var(--st-text-color, #18212b);
  opacity: 0.78;
  margin-bottom: 10px;
}
.wf-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
.wf-node {
  flex: 1 1 112px;
  min-width: 108px;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 2px;
  padding: 10px 11px;
  border-radius: 8px;
  border: 1px solid var(--st-border-color, #cbd5e1);
  background: var(--st-background-color, #ffffff);
  color: var(--st-text-color, #18212b);
  cursor: pointer;
  text-align: left;
  transition: transform 120ms ease, border-color 120ms ease, box-shadow 120ms ease;
}
.wf-node:hover {
  transform: translateY(-2px);
  border-color: var(--st-primary-color, #1f5a99);
  box-shadow: 0 4px 12px rgba(31, 90, 153, 0.14);
}
.wf-accent {
  border-color: var(--st-primary-color, #1f5a99);
  background: rgba(31, 90, 153, 0.06);
}
.wf-step {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: var(--st-primary-color, #1f5a99);
}
.wf-name {
  font-size: 12.5px;
  font-weight: 650;
  line-height: 1.25;
}
.wf-sub {
  font-size: 10.5px;
  opacity: 0.72;
  line-height: 1.2;
}
.wf-arrow {
  font-size: 15px;
  font-weight: 700;
  color: var(--st-primary-color, #1f5a99);
  user-select: none;
}
@media (max-width: 900px) {
  .wf-arrow { display: none; }
}
"""

_WORKFLOW_JS = """
export default function (component) {
  const { parentElement, setTriggerValue } = component;
  const buttons = parentElement.querySelectorAll(".wf-node");
  const handlers = [];
  buttons.forEach((btn) => {
    const fn = () => {
      const target = btn.getAttribute("data-target");
      if (target) {
        setTriggerValue("clicked", target);
      }
    };
    btn.addEventListener("click", fn);
    handlers.push([btn, fn]);
  });
  return () => {
    handlers.forEach(([btn, fn]) => btn.removeEventListener("click", fn));
  };
}
"""

_WORKFLOW_COMPONENT = st.components.v2.component(
    "ee5130_workflow_diagram",
    html=_WORKFLOW_HTML,
    css=_WORKFLOW_CSS,
    js=_WORKFLOW_JS,
)


def workflow_diagram(*, key: str = "home_workflow"):
    """Render clickable workflow diagram; returns clicked target id or None."""
    result = _WORKFLOW_COMPONENT(
        key=key,
        data={},
        on_clicked_change=lambda: None,
    )
    return getattr(result, "clicked", None)


# ---------------------------------------------------------------------------
# 2. HTML5 Digit Drawing Canvas (CCv2 — zero third-party deps)
# ---------------------------------------------------------------------------
_CANVAS_HTML = """
<div class="dc-root">
  <canvas id="drawCanvas" width="280" height="280"></canvas>
  <div class="dc-toolbar">
    <button type="button" id="undoBtn" class="dc-btn">Undo</button>
    <button type="button" id="clearBtn" class="dc-btn">Clear</button>
    <button type="button" id="useBtn" class="dc-btn dc-primary">Use drawing</button>
  </div>
  <div class="dc-hint" id="dcHint">Draw a single digit (0–9) in white on black, then click <b>Use drawing</b>.</div>
</div>
"""

_CANVAS_CSS = """
.dc-root {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  font-family: var(--st-font, system-ui, -apple-system, sans-serif);
}
#drawCanvas {
  width: 280px;
  height: 280px;
  background: #000000;
  border: 2px solid var(--st-primary-color, #1f5a99);
  border-radius: 10px;
  cursor: crosshair;
  touch-action: none;
  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.08);
}
.dc-toolbar {
  display: flex;
  gap: 8px;
  width: 280px;
  justify-content: space-between;
}
.dc-btn {
  flex: 1;
  padding: 6px 10px;
  font-size: 12.5px;
  font-weight: 600;
  border-radius: 6px;
  border: 1px solid var(--st-border-color, #cbd5e1);
  background: var(--st-background-color, #ffffff);
  color: var(--st-text-color, #18212b);
  cursor: pointer;
}
.dc-btn:hover {
  border-color: var(--st-primary-color, #1f5a99);
}
.dc-primary {
  flex: 1.5;
  background: var(--st-primary-color, #1f5a99);
  border-color: var(--st-primary-color, #1f5a99);
  color: #ffffff;
}
.dc-primary:hover {
  opacity: 0.92;
}
.dc-hint {
  font-size: 11.5px;
  color: var(--st-text-color, #18212b);
  opacity: 0.72;
  max-width: 280px;
  text-align: center;
  line-height: 1.3;
}
"""

_CANVAS_JS = """
const _stateMap = new WeakMap();

export default function (component) {
  const { parentElement, data, setStateValue } = component;
  const canvas = parentElement.querySelector("#drawCanvas");
  const clearBtn = parentElement.querySelector("#clearBtn");
  const undoBtn = parentElement.querySelector("#undoBtn");
  const useBtn = parentElement.querySelector("#useBtn");
  const hint = parentElement.querySelector("#dcHint");
  if (!canvas || !clearBtn || !undoBtn || !useBtn) return;

  const ctx = canvas.getContext("2d");
  const brushWidth = Number(data?.brush_width ?? 18);

  let st = _stateMap.get(parentElement);
  if (!st) {
    st = { drawing: false, history: [], hasInk: false, lastX: 0, lastY: 0 };
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    _stateMap.set(parentElement, st);
  }

  const getPos = (e) => {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  };

  const onDown = (e) => {
    e.preventDefault();
    canvas.setPointerCapture?.(e.pointerId);
    st.history.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    if (st.history.length > 20) st.history.shift();
    st.drawing = true;
    st.hasInk = true;
    const p = getPos(e);
    st.lastX = p.x;
    st.lastY = p.y;
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(p.x, p.y, brushWidth / 2, 0, Math.PI * 2);
    ctx.fill();
  };

  const onMove = (e) => {
    if (!st.drawing) return;
    e.preventDefault();
    const p = getPos(e);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = brushWidth;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(st.lastX, st.lastY);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
    st.lastX = p.x;
    st.lastY = p.y;
  };

  const onUp = (e) => {
    if (!st.drawing) return;
    st.drawing = false;
  };

  const onClear = () => {
    st.history = [];
    st.hasInk = false;
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setStateValue("image_data", "");
    if (hint) hint.textContent = "Canvas cleared. Draw a digit (0–9) and click Use drawing.";
  };

  const onUndo = () => {
    if (st.history.length === 0) return;
    const prev = st.history.pop();
    ctx.putImageData(prev, 0, 0);
    if (st.history.length === 0) st.hasInk = false;
  };

  const onUse = () => {
    const url = canvas.toDataURL("image/png");
    setStateValue("image_data", url);
    if (hint) hint.textContent = st.hasInk ? "Drawing sent for MNIST preprocessing." : "Canvas looks blank — sending for validation.";
  };

  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onUp);
  clearBtn.addEventListener("click", onClear);
  undoBtn.addEventListener("click", onUndo);
  useBtn.addEventListener("click", onUse);

  return () => {
    canvas.removeEventListener("pointerdown", onDown);
    canvas.removeEventListener("pointermove", onMove);
    canvas.removeEventListener("pointerup", onUp);
    canvas.removeEventListener("pointercancel", onUp);
    clearBtn.removeEventListener("click", onClear);
    undoBtn.removeEventListener("click", onUndo);
    useBtn.removeEventListener("click", onUse);
  };
}
"""

_CANVAS_COMPONENT = st.components.v2.component(
    "ee5130_digit_canvas",
    html=_CANVAS_HTML,
    css=_CANVAS_CSS,
    js=_CANVAS_JS,
)


def digit_canvas(*, brush_width: int = 18, key: str = "digit_canvas") -> str:
    """Render an HTML5 white-on-black drawing canvas; returns PNG data URL or ''."""
    result = _CANVAS_COMPONENT(
        key=key,
        data={"brush_width": int(brush_width)},
        on_image_data_change=lambda: None,
    )
    val = getattr(result, "image_data", "")
    return val if isinstance(val, str) else ""
