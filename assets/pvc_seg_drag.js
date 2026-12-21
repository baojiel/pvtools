/* PV Copilot, Advanced Step 1 "Data correction" card.
 *
 * Drag on the daily performance-ratio chart (#adv-seg-graph) to place a cut:
 * a blue line and a "Picked: YYYY-MM-DD" label follow the pointer, and the
 * date box (#adv-seg-add-date) shows the date live. On release the date is
 * handed to Dash (dash_clientside.set_props), which redraws the chart with the
 * same line; "Add cut" then adds it.
 *
 * The date box is a dcc.Input; this script turns it into a native date input
 * (calendar with month / year list, year can be typed) limited to the record.
 * The value format (YYYY-MM-DD) is the same either way.
 */
(function () {
  var PICK = "pvc-pick";

  function dayString(ms) {
    return new Date(ms).toISOString().slice(0, 10);
  }

  function parseAxisDate(v) {
    if (typeof v === "number") return v;
    var s = String(v).trim().replace(" ", "T");
    if (s.length === 10) s += "T00:00:00";
    return Date.parse(s + (/[zZ]|[+-]\d\d:?\d\d$/.test(s) ? "" : "Z"));
  }

  function dataRange(gd) {
    var lo = null, hi = null;
    (gd.data || []).forEach(function (tr) {
      var x = tr.x || [];
      for (var i = 0; i < x.length; i++) {
        var d = String(x[i]).slice(0, 10);
        if (lo === null || d < lo) lo = d;
        if (hi === null || d > hi) hi = d;
      }
    });
    return [lo, hi];
  }

  function dateAt(gd, e, clamp) {
    var drag = gd.querySelector(".nsewdrag");
    var fl = gd._fullLayout;
    if (!drag || !fl || !fl.xaxis || !fl.xaxis.range) return null;
    var r = drag.getBoundingClientRect();
    var fx = (e.clientX - r.left) / r.width;
    var fy = (e.clientY - r.top) / r.height;
    if (!clamp && (fx < 0 || fx > 1 || fy < 0 || fy > 1)) return null;
    fx = Math.min(1, Math.max(0, fx));
    var t0 = parseAxisDate(fl.xaxis.range[0]), t1 = parseAxisDate(fl.xaxis.range[1]);
    if (!isFinite(t0) || !isFinite(t1)) return null;
    var d = dayString(t0 + fx * (t1 - t0));
    var lim = dataRange(gd);
    if (lim[0] && d < lim[0]) d = lim[0];
    if (lim[1] && d > lim[1]) d = lim[1];
    return d;
  }

  function showPick(gd, d) {
    var lay = gd.layout || {};
    var shapes = (lay.shapes || []).filter(function (s) { return s.name !== PICK; });
    var annots = (lay.annotations || []).filter(function (a) { return a.name !== PICK; });
    shapes.push({name: PICK, type: "line", xref: "x", yref: "paper", x0: d, x1: d, y0: 0, y1: 1,
                 line: {color: "#2f6bff", width: 2}});
    annots.push({name: PICK, x: d, y: 1, xref: "x", yref: "paper", text: "Picked: " + d,
                 showarrow: false, yanchor: "bottom", font: {size: 11, color: "#2f6bff"}});
    window.Plotly.relayout(gd, {shapes: shapes, annotations: annots});
    var inp = document.getElementById("adv-seg-add-date");
    if (inp) inp.value = d;              // live display; committed on release
  }

  function attach(gd) {
    if (gd.__pvcSegDrag) return;
    gd.__pvcSegDrag = true;
    var dragging = false, last = null;
    gd.addEventListener("mousedown", function (e) {
      if (e.button !== 0) return;
      var d = dateAt(gd, e, false);
      if (!d) return;
      dragging = true; last = d;
      showPick(gd, d);
      e.preventDefault(); e.stopPropagation();
    }, true);
    window.addEventListener("mousemove", function (e) {
      if (!dragging) return;
      var d = dateAt(gd, e, true);
      if (d && d !== last) { last = d; showPick(gd, d); }
    });
    window.addEventListener("mouseup", function () {
      if (!dragging) return;
      dragging = false;
      if (last && window.dash_clientside && window.dash_clientside.set_props) {
        window.dash_clientside.set_props("adv-seg-add-date", {value: last});
      }
    });
  }

  function upgradeDateBox(gd) {
    var inp = document.getElementById("adv-seg-add-date");
    if (!inp) return;
    if (inp.type !== "date") inp.type = "date";
    if (gd && gd.data) {
      var lim = dataRange(gd);
      if (lim[0]) inp.min = lim[0];
      if (lim[1]) inp.max = lim[1];
    }
  }

  setInterval(function () {
    var gd = document.querySelector("#adv-seg-graph .js-plotly-plot");
    if (gd && gd._fullLayout && window.Plotly) attach(gd);
    upgradeDateBox(gd);
  }, 400);
})();
