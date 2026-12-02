/* Closed-set handwriting recognizer for Avery 動詞默詞語.
   Vanilla JS MLP (32x32 -> 192 ReLU -> 89 softmax). No network calls, no API keys.
*/
(function (root) {
  "use strict";

  var SIZE = 32;
  var INPUT = SIZE * SIZE;
  var ready = false;
  var loadError = null;
  var labels = [];
  var hidden = 0;
  var W1 = null;
  var b1 = null;
  var W2 = null;
  var b2 = null;

  function relu(x) { return x > 0 ? x : 0; }

  function softmax(logits) {
    var m = -Infinity;
    var i;
    for (i = 0; i < logits.length; i++) if (logits[i] > m) m = logits[i];
    var sum = 0;
    var p = new Float32Array(logits.length);
    for (i = 0; i < logits.length; i++) {
      p[i] = Math.exp(logits[i] - m);
      sum += p[i];
    }
    for (i = 0; i < logits.length; i++) p[i] /= sum || 1;
    return p;
  }

  function infer(feat) {
    var i, j, h, n, s, row;
    h = hidden;
    n = labels.length;
    var hid = new Float32Array(h);
    for (i = 0; i < h; i++) {
      s = b1[i];
      row = i * INPUT;
      for (j = 0; j < INPUT; j++) s += W1[row + j] * feat[j];
      hid[i] = relu(s);
    }
    var logits = new Float32Array(n);
    for (i = 0; i < n; i++) {
      s = b2[i];
      row = i * h;
      for (j = 0; j < h; j++) s += W2[row + j] * hid[j];
      logits[i] = s;
    }
    var probs = softmax(logits);
    var best = 0;
    for (i = 1; i < n; i++) if (probs[i] > probs[best]) best = i;
    return { index: best, label: labels[best], probs: probs, confidence: probs[best] };
  }

  function resizeArea(src, sw, sh) {
    var dw = SIZE, dh = SIZE;
    var out = new Float32Array(dw * dh);
    var y, x, y0, y1, x0, x1, sum, wt, vy, vx, iy0, iy1, ix0, ix1, yy, xx, yStart, yEnd, xStart, xEnd;
    for (y = 0; y < dh; y++) {
      y0 = y * sh / dh;
      y1 = (y + 1) * sh / dh;
      iy0 = Math.floor(y0);
      iy1 = Math.min(sh, Math.ceil(y1));
      for (x = 0; x < dw; x++) {
        x0 = x * sw / dw;
        x1 = (x + 1) * sw / dw;
        ix0 = Math.floor(x0);
        ix1 = Math.min(sw, Math.ceil(x1));
        sum = 0;
        wt = 0;
        for (yy = iy0; yy < iy1; yy++) {
          yStart = Math.max(y0, yy);
          yEnd = Math.min(y1, yy + 1);
          vy = yEnd - yStart;
          if (vy <= 0) continue;
          for (xx = ix0; xx < ix1; xx++) {
            xStart = Math.max(x0, xx);
            xEnd = Math.min(x1, xx + 1);
            vx = xEnd - xStart;
            if (vx <= 0) continue;
            sum += src[yy * sw + xx] * vy * vx;
            wt += vy * vx;
          }
        }
        out[y * dw + x] = wt > 0 ? sum / wt : 255;
      }
    }
    return out;
  }

  function preprocessImageData(imgData) {
    var data = imgData.data;
    var w = imgData.width;
    var h = imgData.height;
    var gray = new Float32Array(w * h);
    var i, x, y, r, g, b, a, lum, idx;
    var minX = w, minY = h, maxX = -1, maxY = -1;
    for (y = 0; y < h; y++) {
      for (x = 0; x < w; x++) {
        idx = (y * w + x) * 4;
        r = data[idx]; g = data[idx + 1]; b = data[idx + 2]; a = data[idx + 3];
        if (a < 20) {
          lum = 255;
        } else {
          lum = 0.299 * r + 0.587 * g + 0.114 * b;
          lum = lum * (a / 255) + 255 * (1 - a / 255);
        }
        gray[y * w + x] = lum;
        if (lum < 240) {
          if (x < minX) minX = x;
          if (y < minY) minY = y;
          if (x > maxX) maxX = x;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX < minX) return { empty: true, feat: null, inkRatio: 0 };
    var cw = maxX - minX + 1;
    var ch = maxY - minY + 1;
    var ink = 0;
    var crop = new Float32Array(cw * ch);
    for (y = 0; y < ch; y++) {
      for (x = 0; x < cw; x++) {
        lum = gray[(minY + y) * w + (minX + x)];
        crop[y * cw + x] = lum;
        if (lum < 240) ink++;
      }
    }
    var inkRatio = ink / (w * h);
    if (ink < 8) return { empty: true, feat: null, inkRatio: inkRatio };
    var side = Math.ceil(Math.max(cw, ch) * 1.18);
    if (side < 8) side = 8;
    var canvas = new Float32Array(side * side);
    canvas.fill(255);
    var oy = Math.floor((side - ch) / 2);
    var ox = Math.floor((side - cw) / 2);
    for (y = 0; y < ch; y++) {
      for (x = 0; x < cw; x++) {
        canvas[(oy + y) * side + (ox + x)] = crop[y * cw + x];
      }
    }
    var resized = resizeArea(canvas, side, side);
    var feat = new Float32Array(INPUT);
    for (i = 0; i < INPUT; i++) {
      var v = (255 - resized[i]) / 255;
      feat[i] = v < 0 ? 0 : v > 1 ? 1 : v;
    }
    return { empty: false, feat: feat, inkRatio: inkRatio };
  }

  function predictImageData(imgData) {
    if (!ready) throw new Error("recognizer not ready");
    var pre = preprocessImageData(imgData);
    if (pre.empty) {
      return { empty: true, ok: false, recognized: "", confidence: 0, expectedProb: 0 };
    }
    return Object.assign({ empty: false }, infer(pre.feat));
  }

  function judgeImageData(imgData, expected) {
    if (!ready) throw new Error("recognizer not ready");
    var pre = preprocessImageData(imgData);
    if (pre.empty) {
      return {
        ok: false,
        empty: true,
        recognized: "",
        expected: expected,
        confidence: 0,
        expectedProb: 0,
        uncertain: false
      };
    }
    var pred = infer(pre.feat);
    var expectedIndex = labels.indexOf(expected);
    var expectedProb = expectedIndex >= 0 ? pred.probs[expectedIndex] : 0;
    var ok = pred.label === expected;
    var uncertain = (!ok && expectedProb >= 0.15) || (ok && pred.confidence < 0.4);
    return {
      ok: ok,
      empty: false,
      recognized: pred.label,
      expected: expected,
      confidence: pred.confidence,
      expectedProb: expectedProb,
      uncertain: uncertain
    };
  }

  function load(jsonUrl, binUrl) {
    ready = false;
    loadError = null;
    return Promise.all([
      fetch(jsonUrl).then(function (r) { if (!r.ok) throw new Error("meta " + r.status); return r.json(); }),
      fetch(binUrl).then(function (r) { if (!r.ok) throw new Error("bin " + r.status); return r.arrayBuffer(); })
    ]).then(function (pair) {
      var meta = pair[0];
      var buf = pair[1];
      SIZE = meta.size || 32;
      INPUT = SIZE * SIZE;
      hidden = meta.hidden;
      labels = meta.labels.slice();
      var n = meta.n_classes;
      var f32 = new Float32Array(buf);
      var i = 0;
      W1 = f32.subarray(i, i + hidden * INPUT); i += hidden * INPUT;
      b1 = f32.subarray(i, i + hidden); i += hidden;
      W2 = f32.subarray(i, i + n * hidden); i += n * hidden;
      b2 = f32.subarray(i, i + n); i += n;
      if (i !== f32.length) throw new Error("weight length mismatch " + i + " vs " + f32.length);
      ready = true;
      return true;
    }).catch(function (err) {
      loadError = String(err && err.message ? err.message : err);
      ready = false;
      return false;
    });
  }

  root.AveryRecognizer = {
    load: load,
    isReady: function () { return ready; },
    loadError: function () { return loadError; },
    labels: function () { return labels.slice(); },
    preprocessImageData: preprocessImageData,
    predictFeat: function (feat) { return infer(feat); },
    predictImageData: predictImageData,
    judgeImageData: judgeImageData
  };
})(typeof window !== "undefined" ? window : globalThis);
