/* Selection for the EL localization demo on /pv-image.
   Dragging an example thumbnail (.pv-loc-thumb, data-qid) onto #loc-drop-zone,
   or tapping it, writes its id into the dcc.Store 'loc-selected'; the ✕ button
   clears it. The Dash callback in page_supporting_files/pv_el_localization.py
   then shows the selection. Listeners are delegated on document, so they
   survive Dash re-rendering the thumbnails. */
(function () {
    function select(qid) {
        if (window.dash_clientside && window.dash_clientside.set_props) {
            window.dash_clientside.set_props('loc-selected', {data: qid});
        }
    }

    document.addEventListener('click', function (e) {
        var el = e.target;
        if (!el || !el.closest) { return; }
        var thumb = el.closest('.pv-loc-thumb');
        if (thumb) { select(thumb.getAttribute('data-qid')); return; }
        if (el.closest('#loc-clear-btn')) { select(null); }
    });

    function dropZone(el) {
        return el && el.closest ? el.closest('#loc-drop-zone') : null;
    }

    document.addEventListener('dragstart', function (e) {
        var t = e.target;
        if (!t || !t.classList || !t.classList.contains('pv-loc-thumb')) { return; }
        e.dataTransfer.setData('text/plain', 'el-loc:' + t.getAttribute('data-qid'));
        e.dataTransfer.effectAllowed = 'copy';
        document.body.classList.add('pv-loc-dragging');
    });

    document.addEventListener('dragend', function () {
        document.body.classList.remove('pv-loc-dragging');
        var z = document.getElementById('loc-drop-zone');
        if (z) { z.classList.remove('pv-loc-dragover'); }
    });

    document.addEventListener('dragover', function (e) {
        var z = dropZone(e.target);
        if (!z) { return; }
        e.preventDefault();
        e.dataTransfer.dropEffect = 'copy';
        z.classList.add('pv-loc-dragover');
    });

    document.addEventListener('dragleave', function (e) {
        var z = dropZone(e.target);
        if (z && !z.contains(e.relatedTarget)) { z.classList.remove('pv-loc-dragover'); }
    });

    document.addEventListener('drop', function (e) {
        var z = dropZone(e.target);
        if (!z) { return; }
        e.preventDefault();
        z.classList.remove('pv-loc-dragover');
        document.body.classList.remove('pv-loc-dragging');
        var txt = e.dataTransfer.getData('text/plain') || '';
        var m = /^el-loc:(C\d+)$/.exec(txt);
        if (m) { select(m[1]); }
    });
})();

/* Pop-up (lightbox) for the localization result images: click an image or its
   ⤢ button to enlarge; close with ✕, a click on the backdrop, or Esc. */
(function () {
    var box = null;

    function close() {
        if (box) { box.classList.remove('pv-loc-lb-open'); }
    }

    function open(img) {
        if (!box) {
            box = document.createElement('div');
            box.className = 'pv-loc-lb';
            box.innerHTML =
                '<div class="pv-loc-lb-panel" role="dialog" aria-modal="true">' +
                '<button class="pv-loc-lb-close" aria-label="Close">✕</button>' +
                '<div class="pv-loc-lb-imgwrap"><img class="pv-loc-lb-img" alt="">' +
                '<div class="pv-loc-lb-legend"></div></div></div>';
            document.body.appendChild(box);
            box.addEventListener('click', function (e) {
                if (e.target === box || e.target.closest('.pv-loc-lb-close')) { close(); }
            });
        }
        box.querySelector('.pv-loc-lb-img').src = img.src;
        var names = {gt: 'Ground truth', pred: img.getAttribute('data-model') || 'Model',
                     both: 'Overlap'};
        var leg = box.querySelector('.pv-loc-lb-legend');
        leg.innerHTML = '';
        (img.getAttribute('data-legend') || '').split(' ').forEach(function (k) {
            if (!names[k]) { return; }
            var row = document.createElement('div');
            var sw = document.createElement('span');
            sw.className = 'pv-loc-swatch pv-loc-swatch-' + k;
            row.appendChild(sw);
            row.appendChild(document.createTextNode(names[k]));
            leg.appendChild(row);
        });
        leg.style.display = leg.children.length ? '' : 'none';
        box.classList.add('pv-loc-lb-open');
    }

    document.addEventListener('click', function (e) {
        var el = e.target;
        if (!el || !el.closest) { return; }
        var wrap = el.closest('.pv-loc-zoomwrap');
        if (!wrap) { return; }
        var img = wrap.querySelector('img');
        if (img) { open(img); }
    });

    document.addEventListener('keydown', function (e) {
        if (e.key === 'Escape') { close(); }
    });
})();

/* Elapsed-time ticker for the progress lines (llm_job_progress.py). The server
   renders <span class="pv-job-elapsed" data-elapsed="12.3">; between polls we
   keep counting locally so the number moves smoothly every second. */
(function () {
    function fmt(s) {
        s = Math.max(0, s);
        if (s < 60) { return Math.floor(s) + ' s'; }
        var m = Math.floor(s / 60), r = Math.floor(s % 60);
        return m + ':' + (r < 10 ? '0' : '') + r + ' min';
    }
    setInterval(function () {
        var els = document.querySelectorAll('.pv-job-elapsed[data-elapsed]');
        for (var i = 0; i < els.length; i++) {
            var el = els[i];
            // Dash may reuse the element for the next poll or the next run, so
            // re-anchor whenever the server sends a new value.
            if (el.dataset.seen !== el.dataset.elapsed) {
                el.dataset.seen = el.dataset.elapsed;
                el.dataset.t0 = String(Date.now() - parseFloat(el.dataset.elapsed) * 1000);
            }
            el.textContent = fmt((Date.now() - parseFloat(el.dataset.t0)) / 1000);
        }
    }, 250);
})();
