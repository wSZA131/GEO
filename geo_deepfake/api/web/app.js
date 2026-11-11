(function () {
  'use strict';

  var SVG_NS = 'http://www.w3.org/2000/svg';

  function $(sel, root) { return (root || document).querySelector(sel); }
  function $$(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }

  var fmt = {
    pct: function (v, d) {
      if (v === null || v === undefined || !isFinite(v)) return '—';
      return (v * 100).toFixed(d === undefined ? 1 : d) + '%';
    },
    num: function (v, d) {
      if (v === null || v === undefined || !isFinite(v)) return '—';
      return Number(v).toFixed(d === undefined ? 3 : d);
    },
    ms: function (v) {
      if (v === null || v === undefined || !isFinite(v)) return '—';
      return v >= 100 ? v.toFixed(0) + ' ms' : v.toFixed(1) + ' ms';
    },
    bytes: function (n) {
      if (!isFinite(n)) return '—';
      var units = ['B', 'KB', 'MB', 'GB'];
      var i = 0;
      while (n >= 1024 && i < units.length - 1) { n /= 1024; i += 1; }
      return n.toFixed(i === 0 ? 0 : 1) + ' ' + units[i];
    }
  };

  var state = {
    threshold: 0.5,
    detect: { mode: 'image', file: null, audio: null, objectUrl: null, audioUrl: null, busy: false, history: [] },
    dash: { runs: [], current: null, analysis: null, loaded: false }
  };

  var MODE_META = {
    image: { label: '图片', accept: 'image/*', prefix: 'image/', hint: '支持 JPG / PNG / WebP，单文件 ≤ 200 MB' },
    video: { label: '视频', accept: 'video/*', prefix: 'video/', hint: '支持 MP4 / MOV / AVI，单文件 ≤ 200 MB' },
    audio: { label: '音频', accept: 'audio/*', prefix: 'audio/', hint: '支持 WAV / FLAC / MP3，单文件 ≤ 200 MB' }
  };

  /* ------------------------------------------------------------ 通用 DOM / 请求 */

  function getJSON(url) {
    return fetch(url, { headers: { Accept: 'application/json' } }).then(function (res) {
      if (!res.ok) throw new Error('HTTP ' + res.status);
      return res.json();
    });
  }

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function chip(label, value, accent) {
    var node = el('span', 'chip' + (accent ? ' accent' : ''));
    node.append(el('span', null, label + ' '));
    node.append(el('b', null, value));
    return node;
  }

  /* ------------------------------------------------------------ SVG 图表 */

  function svgNode(tag, attrs, text) {
    var node = document.createElementNS(SVG_NS, tag);
    if (attrs) Object.keys(attrs).forEach(function (key) { node.setAttribute(key, attrs[key]); });
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function makeSvg(container, height) {
    container.innerHTML = '';
    var svg = svgNode('svg', { viewBox: '0 0 720 ' + height, class: 'chart' });
    container.append(svg);
    return svg;
  }

  function clamp(v, lo, hi) { return Math.min(Math.max(v, lo), hi); }

  function lineChart(container, opts) {
    var labels = opts.labels || [];
    var series = opts.series || [];
    var yMin = opts.yMin === undefined ? 0 : opts.yMin;
    var yMax = opts.yMax === undefined ? 1 : opts.yMax;
    var yTicks = opts.yTicks || 5;
    var yFmt = opts.yFmt || function (v) { return v.toFixed(2); };
    var height = opts.height || 240;
    var threshold = opts.threshold;
    var thresholdLabel = opts.thresholdLabel || '阈值';

    var W = 720;
    var m = { l: 54, r: 16, t: 34, b: 32 };
    var svg = makeSvg(container, height);
    var iw = W - m.l - m.r;
    var ih = height - m.t - m.b;
    var n = Math.max(labels.length, 1);
    var span = (yMax - yMin) || 1;

    function xAt(i) { return n === 1 ? m.l + iw / 2 : m.l + (iw * i) / (n - 1); }
    function yAt(v) { return m.t + ih * (1 - (clamp(v, yMin, yMax) - yMin) / span); }

    for (var t = 0; t <= yTicks; t += 1) {
      var yv = yMin + (span * t) / yTicks;
      var y = yAt(yv);
      svg.append(svgNode('line', { x1: m.l, x2: W - m.r, y1: y, y2: y, class: 'grid' }));
      svg.append(svgNode('text', { x: m.l - 9, y: y + 3.5, class: 'tick', 'text-anchor': 'end' }, yFmt(yv)));
    }
    svg.append(svgNode('line', { x1: m.l, x2: W - m.r, y1: m.t + ih, y2: m.t + ih, class: 'axis' }));

    var step = Math.ceil(n / 16);
    labels.forEach(function (lb, i) {
      if (i % step !== 0 && i !== n - 1) return;
      svg.append(svgNode('text', { x: xAt(i), y: height - 9, class: 'tick', 'text-anchor': 'middle' }, String(lb)));
    });

    if (threshold !== null && threshold !== undefined && threshold >= yMin && threshold <= yMax) {
      var ty = yAt(threshold);
      svg.append(svgNode('line', { x1: m.l, x2: W - m.r, y1: ty, y2: ty, class: 'threshold' }));
      svg.append(svgNode('text', { x: W - m.r, y: ty - 5, class: 'threshold-text', 'text-anchor': 'end' }, thresholdLabel + ' ' + fmt.num(threshold, 3)));
    }

    series.forEach(function (s) {
      var pts = [];
      s.values.forEach(function (v, i) {
        if (Number.isFinite(v)) pts.push([xAt(i), yAt(v)]);
      });
      if (!pts.length) return;
      if (pts.length > 1) {
        var d = pts.map(function (p, i) { return (i ? 'L' : 'M') + p[0].toFixed(1) + ',' + p[1].toFixed(1); }).join(' ');
        svg.append(svgNode('path', { d: d, class: 'series-line', stroke: s.color, 'vector-effect': 'non-scaling-stroke' }));
      }
      pts.forEach(function (p) {
        svg.append(svgNode('circle', { cx: p[0], cy: p[1], r: 2.8, class: 'series-dot', fill: s.color }));
      });
    });

    var lx = m.l;
    series.forEach(function (s) {
      svg.append(svgNode('circle', { cx: lx + 4, cy: 14, r: 3.6, fill: s.color }));
      svg.append(svgNode('text', { x: lx + 13, y: 17.5, class: 'legend-text' }, s.name));
      lx += 22 + String(s.name).length * 7.4;
    });
  }

  function barChart(container, opts) {
    var labels = opts.labels || [];
    var values = opts.values || [];
    var colors = opts.colors || [];
    var yMax = opts.yMax === undefined ? 1 : opts.yMax;
    var yFmt = opts.yFmt || function (v) { return v.toFixed(2); };
    var valueFmt = opts.valueFmt;
    var threshold = opts.threshold;
    var height = opts.height || 230;

    var W = 720;
    var m = { l: 54, r: 16, t: 22, b: 32 };
    var svg = makeSvg(container, height);
    var iw = W - m.l - m.r;
    var ih = height - m.t - m.b;
    var n = Math.max(values.length, 1);
    var band = iw / n;
    var bw = Math.min(48, band * 0.62);
    var base = m.t + ih;

    function yAt(v) { return m.t + ih * (1 - clamp(v, 0, yMax) / (yMax || 1)); }

    for (var t = 0; t <= 5; t += 1) {
      var yv = (yMax * t) / 5;
      var y = yAt(yv);
      svg.append(svgNode('line', { x1: m.l, x2: W - m.r, y1: y, y2: y, class: 'grid' }));
      svg.append(svgNode('text', { x: m.l - 9, y: y + 3.5, class: 'tick', 'text-anchor': 'end' }, yFmt(yv)));
    }

    values.forEach(function (v, i) {
      var x = m.l + band * i + (band - bw) / 2;
      var top = yAt(v);
      var color = colors[i] || '#22d3ee';
      svg.append(svgNode('rect', {
        x: x, y: top, width: bw, height: Math.max(base - top, 1), rx: 4,
        fill: color, 'fill-opacity': 0.72, stroke: color, 'stroke-opacity': 0.9
      }));
      if (valueFmt && n <= 20) {
        svg.append(svgNode('text', { x: x + bw / 2, y: top - 5, class: 'value-text', 'text-anchor': 'middle' }, valueFmt(v)));
      }
      svg.append(svgNode('text', { x: x + bw / 2, y: height - 9, class: 'bar-label', 'text-anchor': 'middle' }, String(labels[i] === undefined ? i + 1 : labels[i])));
    });

    if (threshold !== null && threshold !== undefined) {
      var ty = yAt(threshold);
      svg.append(svgNode('line', { x1: m.l, x2: W - m.r, y1: ty, y2: ty, class: 'threshold' }));
    }
  }

  function emptyChart(selector, text) {
    var box = $(selector);
    if (!box) return;
    box.innerHTML = '';
    box.append(el('p', 'muted', text));
  }

  function probColor(p, threshold) {
    if (p >= Math.max(0.75, threshold)) return '#f87171';
    if (p >= threshold) return '#fbbf24';
    return '#34d399';
  }

  function renderGauge(prob, threshold) {
    var box = $('#gauge');
    box.innerHTML = '';
    var W = 176, H = 148, cx = W / 2, cy = 84, r = 62, sw = 13;
    var C = 2 * Math.PI * r;
    var sweep = 0.75;
    var color = probColor(prob, threshold);

    var svg = svgNode('svg', { viewBox: '0 0 ' + W + ' ' + H, class: 'chart' });
    svg.append(svgNode('circle', {
      cx: cx, cy: cy, r: r, fill: 'none', class: 'gauge-track', 'stroke-width': sw,
      'stroke-linecap': 'round', 'stroke-dasharray': (C * sweep) + ' ' + C,
      transform: 'rotate(135 ' + cx + ' ' + cy + ')'
    }));
    svg.append(svgNode('circle', {
      cx: cx, cy: cy, r: r, fill: 'none', stroke: color, 'stroke-width': sw, class: 'gauge-value',
      'stroke-linecap': 'round', 'stroke-dasharray': (C * sweep * clamp(prob, 0, 1)) + ' ' + C,
      transform: 'rotate(135 ' + cx + ' ' + cy + ')'
    }));

    var rad = (135 + 270 * clamp(threshold, 0, 1)) * Math.PI / 180;
    svg.append(svgNode('line', {
      x1: cx + Math.cos(rad) * (r - 9), y1: cy + Math.sin(rad) * (r - 9),
      x2: cx + Math.cos(rad) * (r + 9), y2: cy + Math.sin(rad) * (r + 9),
      stroke: 'rgba(226,232,240,0.6)', 'stroke-width': 2, 'stroke-linecap': 'round'
    }));

    svg.append(svgNode('text', { x: cx, y: cy + 6, class: 'gauge-num', 'text-anchor': 'middle' }, fmt.pct(prob, 1)));
    svg.append(svgNode('text', { x: cx, y: cy + 24, class: 'gauge-unit', 'text-anchor': 'middle' }, 'fake_prob'));
    box.append(svg);
  }

  /* ------------------------------------------------------------ 视图切换 */

  var VIEW_META = {
    detect: { title: '实时检测', sub: '图片 / 视频 / 音频 → 伪造概率 · 融合判决 · GEO 可信评分' },
    dashboard: { title: '实验看板', sub: '训练 / 评测 / 鲁棒性 / 延迟 / 消融的实测结果' }
  };

  function switchView(view) {
    $$('.nav-item').forEach(function (btn) { btn.classList.toggle('active', btn.dataset.view === view); });
    $$('.view').forEach(function (sec) { sec.classList.toggle('active', sec.id === 'view-' + view); });
    $('#view-title').textContent = VIEW_META[view].title;
    $('#view-sub').textContent = VIEW_META[view].sub;
    if (view === 'dashboard' && !state.dash.loaded) {
      state.dash.loaded = true;
      initDashboard();
    }
  }

  /* ------------------------------------------------------------ 健康状态 */

  function loadHealth() {
    var dot = $('#status-dot');
    var text = $('#status-text');
    var box = $('#health-chips');
    getJSON('/healthz').then(function (h) {
      if (typeof h.threshold === 'number') state.threshold = h.threshold;
      dot.classList.remove('err');
      dot.classList.add('ok');
      text.textContent = '服务在线 · ' + h.device;
      box.innerHTML = '';
      box.append(
        chip('骨干', h.backbone),
        chip('输入', h.image_size + '×' + h.image_size),
        chip('阈值', Number(h.threshold).toFixed(2)),
        chip('音频', h.audio_module ? '已加载' : '未加载', !!h.audio_module)
      );
      $('#gauge-thr').textContent = Number(state.threshold).toFixed(2);
    }).catch(function () {
      dot.classList.remove('ok');
      dot.classList.add('err');
      text.textContent = '服务不可用';
      box.innerHTML = '';
      box.append(chip('状态', '离线'));
    });
  }

  /* ------------------------------------------------------------ 检测页 */

  function showError(message) {
    var box = $('#error-box');
    box.textContent = message;
    box.hidden = false;
  }

  function hideError() { $('#error-box').hidden = true; }

  function setMode(mode) {
    if (state.detect.mode === mode) return;
    state.detect.mode = mode;
    $$('#mode-seg .seg-btn').forEach(function (b) { b.classList.toggle('active', b.dataset.mode === mode); });
    var meta = MODE_META[mode];
    var input = $('#file-input');
    input.value = '';
    input.accept = meta.accept;
    $('#dz-hint').textContent = meta.hint;
    $('#video-extra').hidden = mode !== 'video';
    state.detect.audio = null;
    $('#audio-input').value = '';
    $('#audio-name').textContent = '';
    clearFile();
    hideError();
  }

  function clearFile() {
    var d = state.detect;
    if (d.objectUrl) { URL.revokeObjectURL(d.objectUrl); d.objectUrl = null; }
    d.file = null;
    $('#preview').innerHTML = '';
    $('#preview').hidden = true;
    $('#dz-placeholder').hidden = false;
    $('#submit-btn').disabled = true;
  }

  function setFile(file) {
    if (!file) return;
    var meta = MODE_META[state.detect.mode];
    if (file.type && file.type.indexOf(meta.prefix) !== 0) {
      showError('文件类型与当前模式不匹配（当前为「' + meta.label + '」模式）');
      return;
    }
    hideError();
    state.detect.file = file;
    renderPreview();
  }

  function renderPreview() {
    var d = state.detect;
    var box = $('#preview');
    box.innerHTML = '';
    if (!d.file) {
      box.hidden = true;
      $('#dz-placeholder').hidden = false;
      $('#submit-btn').disabled = true;
      return;
    }
    if (d.objectUrl) URL.revokeObjectURL(d.objectUrl);
    d.objectUrl = URL.createObjectURL(d.file);
    box.hidden = false;
    $('#dz-placeholder').hidden = true;

    var node;
    if (d.mode === 'image') {
      node = el('img');
      node.alt = '预览';
    } else if (d.mode === 'video') {
      node = el('video');
      node.controls = true;
      node.muted = true;
      node.playsInline = true;
    } else {
      node = el('audio');
      node.controls = true;
    }
    node.src = d.objectUrl;
    box.append(node);
    box.append(el('p', 'preview-meta', d.file.name + ' · ' + fmt.bytes(d.file.size)));
    $('#submit-btn').disabled = false;
  }

  function bindDetect() {
    $$('#mode-seg .seg-btn').forEach(function (btn) {
      btn.addEventListener('click', function () { setMode(btn.dataset.mode); });
    });

    var dz = $('#dropzone');
    var input = $('#file-input');

    dz.addEventListener('click', function (event) {
      if (event.target.closest('video, audio, button, a')) return;
      input.click();
    });
    dz.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        input.click();
      }
    });
    input.addEventListener('change', function () {
      if (input.files && input.files[0]) setFile(input.files[0]);
    });

    ['dragenter', 'dragover'].forEach(function (type) {
      dz.addEventListener(type, function (event) {
        event.preventDefault();
        dz.classList.add('drag');
      });
    });
    ['dragleave', 'dragend'].forEach(function (type) {
      dz.addEventListener(type, function () { dz.classList.remove('drag'); });
    });
    dz.addEventListener('drop', function (event) {
      event.preventDefault();
      dz.classList.remove('drag');
      var file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) setFile(file);
    });

    $('#audio-input').addEventListener('change', function (event) {
      var file = event.target.files && event.target.files[0];
      state.detect.audio = file || null;
      $('#audio-name').textContent = file ? '已选音轨：' + file.name : '';
    });

    $('#frames-range').addEventListener('input', function (event) {
      $('#frames-val').textContent = event.target.value;
    });

    var prov = $('#prov-range');
    var dup = $('#dup-range');
    var geoBox = $('#geo-box');
    prov.addEventListener('input', function () { $('#prov-val').textContent = Number(prov.value).toFixed(2); });
    dup.addEventListener('input', function () { $('#dup-val').textContent = Number(dup.value).toFixed(2); });
    $('#geo-toggle').addEventListener('change', function (event) {
      geoBox.classList.toggle('off', !event.target.checked);
    });

    $('#submit-btn').addEventListener('click', submit);
  }

  function toggleBusy(busy) {
    var btn = $('#submit-btn');
    btn.classList.toggle('busy', busy);
    btn.textContent = busy ? '检测中…' : '开始检测';
    btn.disabled = busy ? true : !state.detect.file;
  }

  function submit() {
    var d = state.detect;
    if (!d.file || d.busy) return;
    d.busy = true;
    toggleBusy(true);
    hideError();

    var params = new URLSearchParams();
    if ($('#geo-toggle').checked) {
      params.set('provenance', $('#prov-range').value);
      params.set('duplication', $('#dup-range').value);
    }

    var body = new FormData();
    body.append('file', d.file, d.file.name);
    var url = '/predict/' + d.mode;
    if (d.mode === 'video') {
      params.set('num_frames', $('#frames-range').value);
      if (d.audio) body.append('audio', d.audio, d.audio.name);
    }

    fetch(url + '?' + params.toString(), { method: 'POST', body: body })
      .then(function (res) {
        return res.json().catch(function () { return {}; }).then(function (payload) {
          if (!res.ok) throw new Error(payload.detail || ('HTTP ' + res.status));
          return payload;
        });
      })
      .then(function (payload) {
        renderResult(payload, d.mode);
        addHistory(d.file.name, payload, d.mode);
      })
      .catch(function (err) {
        showError('检测失败：' + (err.message || err));
      })
      .then(function () {
        d.busy = false;
        toggleBusy(false);
      });
  }

  function renderResult(data, mode) {
    var prob = Number(data.fake_prob || 0);
    var trust = Number(data.trust_score || 0);
    var threshold = Number(state.threshold) || 0.5;
    var verdict = data.verdict === 'fake' ? 'fake' : 'real';

    $('#result-empty').hidden = true;
    $('#result-body').hidden = false;

    var badge = $('#verdict-badge');
    badge.hidden = false;
    badge.className = 'badge ' + verdict;
    badge.textContent = verdict === 'fake' ? '疑似伪造' : '可信内容';

    renderGauge(prob, threshold);
    $('#gauge-thr').textContent = threshold.toFixed(2);

    $('#stat-trust').textContent = fmt.pct(trust, 1);
    $('#trust-bar').style.width = (clamp(trust, 0, 1) * 100).toFixed(1) + '%';

    var verdictEl = $('#stat-verdict');
    verdictEl.textContent = verdict === 'fake' ? 'fake' : 'real';
    verdictEl.style.color = verdict === 'fake' ? '#f87171' : '#34d399';

    $('#stat-latency').textContent = fmt.ms(data.latency_ms);

    var deviceText = data.device || '—';
    if (data.num_frames) {
      deviceText += ' · ' + data.num_frames + ' 帧';
      if (data.per_frame_ms) deviceText += ' · ' + data.per_frame_ms.toFixed(2) + ' ms/帧';
    } else if (data.num_chunks) {
      deviceText += ' · ' + data.num_chunks + ' 块';
    }
    var deviceEl = $('#stat-device');
    deviceEl.textContent = deviceText;
    deviceEl.classList.add('small');

    var frameBlock = $('#frame-block');
    var probs = Array.isArray(data.frame_probs) ? data.frame_probs : [];
    if (probs.length && mode !== 'audio') {
      frameBlock.hidden = false;
      var labels = probs.map(function (_, i) { return 'F' + (i + 1); });
      var colors = probs.map(function (p) { return probColor(p, threshold); });
      barChart($('#frame-chart'), {
        labels: labels, values: probs, colors: colors, yMax: 1,
        threshold: threshold, yFmt: function (v) { return v.toFixed(1); },
        valueFmt: function (v) { return v.toFixed(2); }, height: 200
      });
      var max = Math.max.apply(null, probs);
      var min = Math.min.apply(null, probs);
      $('#frame-meta').textContent = probs.length + ' 帧 · 最高 ' + fmt.pct(max, 1) + ' / 最低 ' + fmt.pct(min, 1);
    } else {
      frameBlock.hidden = true;
      $('#frame-meta').textContent = '';
    }

    var fusion = data.fusion || {};
    var components = fusion.components || {};
    var rows = $('#fusion-rows');
    rows.innerHTML = '';
    var entries = [
      ['融合伪造概率', fmt.pct(Number(fusion.fake_prob !== undefined ? fusion.fake_prob : prob), 2)],
      ['视觉模态概率', fmt.pct(components.visual, 2)],
      ['音频模态概率', fmt.pct(components.audio, 2)],
      ['GEO 惩罚项', fmt.pct(components.geo_penalty, 2)],
      ['可信评分', fmt.pct(Number(fusion.trust_score !== undefined ? fusion.trust_score : trust), 2)]
    ];
    if (data.audio_seconds) entries.push(['音频时长', data.audio_seconds.toFixed(2) + ' s']);
    entries.forEach(function (item) {
      var row = el('div', 'kv');
      row.append(el('span', null, item[0]));
      row.append(el('b', null, item[1]));
      rows.append(row);
    });

    var notes = $('#fusion-notes');
    notes.innerHTML = '';
    (fusion.notes || []).forEach(function (note) { notes.append(el('li', null, note)); });
  }

  function addHistory(name, data, mode) {
    state.detect.history.unshift({
      name: name,
      mode: mode,
      prob: Number(data.fake_prob || 0),
      trust: Number(data.trust_score || 0),
      verdict: data.verdict === 'fake' ? 'fake' : 'real',
      time: new Date()
    });
    state.detect.history = state.detect.history.slice(0, 8);
    renderHistory();
  }

  function renderHistory() {
    var body = $('#history-body');
    var items = state.detect.history;
    $('#history-count').textContent = items.length + ' 条';
    body.className = items.length ? '' : 'empty small';
    body.innerHTML = '';
    if (!items.length) {
      body.textContent = '本次会话暂无检测记录';
      return;
    }
    items.forEach(function (item) {
      var row = el('div', 'history-item');
      row.append(el('span', 'history-name', '[' + MODE_META[item.mode].label + '] ' + item.name));
      row.append(el('time', null, item.time.toLocaleTimeString('zh-CN', { hour12: false })));
      row.append(el('span', 'pill ' + item.verdict, fmt.pct(item.prob, 1)));
      row.append(el('span', 'muted', 'trust ' + fmt.pct(item.trust, 0)));
      body.append(row);
    });
  }

  /* ------------------------------------------------------------ 实验看板 */

  function dashError(message) {
    var box = $('#dash-error');
    box.textContent = message;
    box.hidden = false;
  }

  function clearDashError() { $('#dash-error').hidden = true; }

  function initDashboard() {
    var select = $('#run-select');
    getJSON('/api/runs').then(function (payload) {
      state.dash.runs = payload.runs || [];
      select.innerHTML = '';
      if (!state.dash.runs.length) {
        select.append(el('option', null, '无实验数据'));
        dashError('未找到实验数据：' + (payload.runs_dir || 'runs/'));
        return;
      }
      state.dash.runs.forEach(function (run) {
        var option = el('option', null, run.name + (run.primary ? ' · AUC ' + fmt.num(run.primary.auc, 3) : '') + (run.modality === 'audio' ? ' · 音频' : ''));
        option.value = run.name;
        select.append(option);
      });
      var preferred = ['wild_full', 'wild', 'ffpp', 'audio_bal15', 'audio'].filter(function (name) {
        return state.dash.runs.some(function (run) { return run.name === name; });
      })[0];
      var initial = preferred || state.dash.runs[0].name;
      select.value = initial;
      selectRun(initial);
    }).catch(function (err) {
      dashError('读取实验列表失败：' + err.message);
    });

    loadAnalysis();
  }

  function loadAnalysis() {
    getJSON('/api/analysis').then(function (payload) {
      state.dash.analysis = payload;
      renderGeo(payload.ablation);
      renderCross(payload.cross);
      renderFusionTable(payload.ablation);
      renderGallery(payload.figures);
    }).catch(function (err) {
      dashError('读取消融数据失败：' + err.message);
    });
  }

  function selectRun(name) {
    if (!name) return;
    clearDashError();
    getJSON('/api/runs/' + encodeURIComponent(name)).then(function (data) {
      state.dash.current = name;
      renderRunMeta(data);
      renderEval(data);
      renderTraining(data);
      renderBench(data);
      renderRobustness(data);
    }).catch(function (err) {
      dashError('读取实验 ' + name + ' 失败：' + err.message);
    });
  }

  function renderRunMeta(data) {
    var parts = [];
    if (data.artifacts && data.artifacts.length) parts.push(data.artifacts.join(' / '));
    if (data.evals) {
      var splits = Object.keys(data.evals);
      if (splits.length) parts.push('评测: ' + splits.join(' + '));
    }
    parts.push(data.modality === 'audio' ? '音频模态' : '视觉模态');
    $('#run-meta').textContent = parts.join(' · ');
  }

  function metricRow(metrics) {
    var row = el('div', 'kpi-row');
    [
      ['AUC', fmt.num(metrics.auc, 4), true],
      ['EER', fmt.pct(metrics.eer, 2), false],
      ['ACC', fmt.pct(metrics.accuracy, 2), false],
      ['P', fmt.pct(metrics.precision, 2), false],
      ['R', fmt.pct(metrics.recall, 2), false],
      ['F1', fmt.pct(metrics.f1, 2), false]
    ].forEach(function (item) {
      var cell = el('div', 'kpi');
      cell.append(el('span', null, item[0]));
      var value = el('b', item[2] ? 'accent' : null, item[1]);
      cell.append(value);
      row.append(cell);
    });
    return row;
  }

  function renderEval(data) {
    var grid = $('#kpi-grid');
    grid.innerHTML = '';
    var evals = data.evals || {};
    var splits = Object.keys(evals);
    if (!splits.length) {
      grid.append(el('p', 'muted', '该实验没有 eval_*.json 评测文件'));
      return;
    }
    splits.sort(function (a, b) {
      var order = { val: 0, test: 1 };
      return (order[a] === undefined ? 9 : order[a]) - (order[b] === undefined ? 9 : order[b]);
    });
    splits.forEach(function (split) {
      var ev = evals[split];
      var card = el('div', 'kpi-group');

      [[ev.primary_label, ev.primary], [ev.secondary_label, ev.secondary]].forEach(function (pair) {
        if (!pair[1]) return;
        var head = el('div', 'kpi-group-head');
        var splitLabel = split === 'val' ? '验证集' : split === 'test' ? '测试集' : split;
        head.append(el('h4', null, splitLabel + ' · ' + pair[0]));
        var info = (pair[1].num_samples || '—') + ' 样本';
        if (ev.latency && Number.isFinite(ev.latency.p50_ms)) {
          info += ' · p50 ' + ev.latency.p50_ms.toFixed(2) + ' ms';
          if (Number.isFinite(ev.latency.rtf_mean)) info += ' · RTF ' + ev.latency.rtf_mean.toFixed(4);
        }
        head.append(el('span', null, info));
        card.append(head);
        card.append(metricRow(pair[1]));
      });
      grid.append(card);
    });
  }

  function renderTraining(data) {
    var history = data.history || [];
    $('#loss-cap').textContent = history.length ? history.length + ' epoch' : '';
    $('#val-cap').textContent = history.length ? history.length + ' epoch' : '';
    if (!history.length) {
      emptyChart('#chart-loss', '无 train_log.json');
      emptyChart('#chart-val', '无 train_log.json');
      return;
    }
    var labels = history.map(function (item) { return item.epoch; });
    var losses = history.map(function (item) { return item.train_loss; });
    var maxLoss = Math.max.apply(null, losses.concat([0.1]));
    lineChart($('#chart-loss'), {
      labels: labels,
      series: [{ name: 'train loss', color: '#38bdf8', values: losses }],
      yMin: 0, yMax: maxLoss * 1.15, yFmt: function (v) { return v.toFixed(2); }, height: 230
    });
    lineChart($('#chart-val'), {
      labels: labels,
      series: [
        { name: 'val AUC', color: '#34d399', values: history.map(function (i) { return i.val && i.val.auc; }) },
        { name: 'val EER', color: '#f87171', values: history.map(function (i) { return i.val && i.val.eer; }) }
      ],
      yMin: 0, yMax: 1, yFmt: function (v) { return v.toFixed(2); }, height: 230
    });
  }

  function renderBench(data) {
    var bench = data.bench;
    var backends = (bench && bench.backends) || [];
    if (!backends.length) {
      emptyChart('#chart-bench', '无 bench.json');
      $('#bench-table').innerHTML = '';
      $('#bench-cap').textContent = '';
      return;
    }
    var values = backends.map(function (b) { return b.mean_ms; });
    var maxValue = Math.max.apply(null, values.concat([1]));
    barChart($('#chart-bench'), {
      labels: backends.map(function (b) { return b.name; }),
      values: values,
      colors: ['#22d3ee', '#a78bfa', '#fbbf24'],
      yMax: maxValue * 1.3,
      yFmt: function (v) { return v.toFixed(0) + 'ms'; },
      valueFmt: function (v) { return v.toFixed(1) + 'ms'; },
      height: 210
    });
    $('#bench-cap').textContent = [bench.backbone, bench.frames_per_clip ? bench.frames_per_clip + ' 帧/次' : null, bench.window_s ? bench.window_s + ' s 窗' : null]
      .filter(Boolean).join(' · ');

    var table = el('table');
    var thead = el('thead');
    var headRow = el('tr');
    ['后端', 'p50', 'p95', '体积', '参数', '设备'].forEach(function (label) { headRow.append(el('th', null, label)); });
    thead.append(headRow);
    table.append(thead);
    var tbody = el('tbody');
    backends.forEach(function (b) {
      var row = el('tr');
      row.append(el('td', 'num', b.name));
      row.append(el('td', null, fmt.ms(b.p50_ms)));
      row.append(el('td', null, fmt.ms(b.p95_ms)));
      row.append(el('td', null, b.size_MB ? b.size_MB.toFixed(2) + ' MB' : '—'));
      row.append(el('td', null, b.params_M ? b.params_M.toFixed(3) + ' M' : '—'));
      row.append(el('td', null, b.device || '—'));
      tbody.append(row);
    });
    table.append(tbody);
    $('#bench-table').innerHTML = '';
    $('#bench-table').append(table);
  }

  function renderRobustness(data) {
    var rob = data.robustness;
    if (!rob) {
      emptyChart('#chart-jpeg', '无 robustness_*.json');
      emptyChart('#chart-resize', '无 robustness_*.json');
      $('#jpeg-cap').textContent = '';
      $('#resize-cap').textContent = '';
      return;
    }
    var baseline = rob.baseline && rob.baseline.auc;
    $('#jpeg-cap').textContent = '基线 AUC ' + fmt.num(baseline, 4);
    $('#resize-cap').textContent = '基线 AUC ' + fmt.num(baseline, 4);

    function draw(selector, rows, labelPrefix) {
      if (!rows || !rows.length) {
        emptyChart(selector, '该实验无对应扫描数据');
        return;
      }
      var valid = rows.filter(function (r) { return Number.isFinite(r.auc); });
      var aucs = valid.map(function (r) { return r.auc; });
      var refs = Number.isFinite(baseline) ? aucs.concat([baseline]) : aucs;
      var lo = Math.min.apply(null, refs);
      var hi = Math.max.apply(null, refs);
      lineChart($(selector), {
        labels: valid.map(function (r) { return labelPrefix + r.label; }),
        series: [{ name: 'AUC', color: '#22d3ee', values: aucs }],
        yMin: Math.max(0, Math.floor((lo - 0.03) * 20) / 20),
        yMax: Math.min(1, Math.ceil((hi + 0.02) * 20) / 20),
        yFmt: function (v) { return v.toFixed(2); },
        threshold: baseline, thresholdLabel: '基线', height: 230
      });
    }
    draw('#chart-jpeg', rob.jpeg, 'q');
    draw('#chart-resize', rob.resolution, '×');
  }

  function renderGeo(ablation) {
    var contrast = (ablation && ablation.geo && ablation.geo.contrast) || [];
    if (!contrast.length) {
      emptyChart('#chart-geo', '无 ablation_all.json');
      return;
    }
    lineChart($('#chart-geo'), {
      labels: contrast.map(function (c) { return 'fake ' + c.fake_prob; }),
      series: [
        { name: '凭证完备', color: '#34d399', values: contrast.map(function (c) { return c.trust_good_provenance; }) },
        { name: '凭证缺失+高重复', color: '#f87171', values: contrast.map(function (c) { return c.trust_bad_provenance; }) }
      ],
      yMin: 0, yMax: 1, yFmt: function (v) { return v.toFixed(2); }, height: 230
    });
  }

  function renderCross(rows) {
    var box = $('#cross-table');
    box.innerHTML = '';
    if (!rows || !rows.length) {
      box.append(el('p', 'muted', '未找到跨库评测 JSON'));
      return;
    }
    var table = el('table');
    var thead = el('thead');
    var headRow = el('tr');
    ['评测文件', '权重', '视频级 AUC', '视频级 EER', '帧级 AUC', '帧级 EER'].forEach(function (label) {
      headRow.append(el('th', null, label));
    });
    thead.append(headRow);
    table.append(thead);
    var tbody = el('tbody');
    rows.forEach(function (row) {
      var tr = el('tr');
      tr.append(el('td', 'num', row.file));
      tr.append(el('td', null, row.ckpt || '—'));
      tr.append(el('td', 'num', fmt.num(row.video_auc, 4)));
      tr.append(el('td', null, fmt.pct(row.video_eer, 2)));
      tr.append(el('td', 'num', fmt.num(row.frame_auc, 4)));
      tr.append(el('td', null, fmt.pct(row.frame_eer, 2)));
      tbody.append(tr);
    });
    table.append(tbody);
    box.append(table);
  }

  function renderFusionTable(ablation) {
    var box = $('#fusion-table');
    box.innerHTML = '';
    var fusion = ablation && ablation.fusion;
    var weights = (fusion && fusion.weights) || {};
    var keys = Object.keys(weights);
    if (!keys.length) {
      box.append(el('p', 'muted', '无融合消融数据'));
      return;
    }
    var scenarios = [];
    keys.forEach(function (key) {
      Object.keys(weights[key] || {}).forEach(function (name) {
        if (scenarios.indexOf(name) === -1) scenarios.push(name);
      });
    });

    var table = el('table');
    var thead = el('thead');
    var headRow = el('tr');
    headRow.append(el('th', null, '场景'));
    keys.forEach(function (key) { headRow.append(el('th', null, '权重 ' + key)); });
    thead.append(headRow);
    table.append(thead);
    var tbody = el('tbody');
    scenarios.forEach(function (scenario) {
      var tr = el('tr');
      var names = {
        visual_only: '仅视觉',
        audio_only: '仅音频',
        both_agree_fake: '双模态一致',
        both_conflict: '双模态冲突'
      };
      tr.append(el('td', 'num', names[scenario] || scenario));
      keys.forEach(function (key) {
        var item = (weights[key] || {})[scenario];
        tr.append(el('td', null, item ? fmt.num(item.fake_prob, 3) + ' · ' + item.verdict : '—'));
      });
      tbody.append(tr);
    });
    table.append(tbody);
    box.append(table);
    if (fusion.threshold !== undefined && fusion.threshold !== null) {
      box.append(el('p', 'muted', '判决阈值 ' + fusion.threshold));
    }
  }

  function renderGallery(figures) {
    var box = $('#gallery');
    box.innerHTML = '';
    if (!figures || !figures.length) {
      box.append(el('p', 'muted', '未找到 runs/figures 下的图片'));
      return;
    }
    figures.forEach(function (fig) {
      var link = el('a');
      link.href = fig.url;
      link.target = '_blank';
      link.rel = 'noopener';
      var img = el('img');
      img.src = fig.url;
      img.loading = 'lazy';
      img.alt = fig.label;
      link.append(img);
      link.append(el('span', null, fig.label));
      box.append(link);
    });
  }

  /* ------------------------------------------------------------ 启动 */

  function init() {
    $$('.nav-item').forEach(function (btn) {
      btn.addEventListener('click', function () { switchView(btn.dataset.view); });
    });
    $('#run-select').addEventListener('change', function (event) { selectRun(event.target.value); });
    $('#refresh-btn').addEventListener('click', function () {
      state.dash.loaded = true;
      initDashboard();
    });
    bindDetect();
    loadHealth();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
