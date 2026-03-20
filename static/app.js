/**
 * app.js — Realtime Avatar Chat Client
 * =====================================
 *
 * Pipeline:
 *   User input (mic/text)
 *   → WebSocket → server pipeline
 *   → idle_clip (plays immediately)
 *   → text_response (shows in chat)
 *   → video_chunk × N (queued, plays sequentially)
 *
 * Video playback: queue + hidden prefetch element
 *   chunk_000 arrives → play immediately
 *   chunk_001 arrives → prefetched while 000 plays
 *   chunk_000 ends   → 001 ready → plays instantly (zero gap)
 */
(function () {
    "use strict";

    /* ── DOM ──────────────────────────────────────────────────────────── */
    const $ = id => document.getElementById(id);
    const appRoot = $("app");
    const micBtn = $("mic-btn");
    const endBtn = $("end-btn");
    const chatToggle = $("toggle-chat-btn");
    const scrollUp = $("scroll-up-btn");
    const scrollDown = $("scroll-down-btn");
    const speakerBtn = $("speaker-btn");
    const chatBtn = $("chat-btn");
    const chatPanel = $("chat-panel");
    const chatMsgs = $("chat-messages");
    const textInput = $("text-input");
    const sendBtn = $("send-btn");
    const avStatic = $("avatar-static");
    const avVideo = $("avatar-video");
    const avIdle = $("avatar-idle");
    const stDot = $("status-dot");
    const stText = $("status-text");

    /* ── State ────────────────────────────────────────────────────────── */
    let recording = false;
    let processing = false;
    let muted = false;
    let ws = null;
    let recorder = null;
    let micStream = null;
    let audioChunks = [];
    let autoReconnect = true;
    let textSentLocal = false;
    let assistBubble = null;
    let idleActive = false;

    // Progress tracking
    let _totalChunks = 0;
    let _doneChunks = 0;

    // Safety timeout (90s)
    let _processingTimer = null;
    const PROCESSING_TIMEOUT_MS = 90000;

    function _startProcessingTimer() {
        _clearProcessingTimer();
        _processingTimer = setTimeout(() => {
            if (processing) {
                console.log("[JS] processing timeout — auto-reset");
                processing = false;
                textSentLocal = false;
                _totalChunks = 0;
                _doneChunks = 0;
                removeTyping();
                _stopIdle();
                setStatus("ready", "Ready");
                addMsg("Request timed out. Please try again.", "system");
            }
        }, PROCESSING_TIMEOUT_MS);
    }

    function _clearProcessingTimer() {
        if (_processingTimer !== null) {
            clearTimeout(_processingTimer);
            _processingTimer = null;
        }
    }


    /* ════════════════════════════════════════════════════════════════════
     * VIDEO QUEUE — sequential playback with prefetch
     * ════════════════════════════════════════════════════════════════════ */
    const queue = [];
    let playing = false;
    let streamDone = false;
    let _awaitNextChunkTimer = null;
    const NEXT_CHUNK_GRACE_MS = 1500;

    // Hidden prefetch element
    const prefetch = document.createElement("video");
    prefetch.muted = true;
    prefetch.preload = "auto";
    prefetch.setAttribute("playsinline", "");
    Object.assign(prefetch.style, {
        position: "fixed", top: "-9999px",
        width: "1px", height: "1px",
        opacity: "0", pointerEvents: "none"
    });
    document.body.appendChild(prefetch);

    // Progress bar
    const _progressBar = document.createElement("div");
    _progressBar.id = "chunk-progress";
    Object.assign(_progressBar.style, {
        display: "none", height: "3px", borderRadius: "2px",
        background: "linear-gradient(90deg,#4ade80,#22d3ee)",
        transition: "width 0.3s ease", width: "0%",
        marginTop: "4px",
    });
    if (stText && stText.parentNode) {
        stText.parentNode.insertBefore(_progressBar, stText.nextSibling);
    } else {
        document.body.appendChild(_progressBar);
    }

    function _showProgress(done, total) {
        if (!total || total <= 0) { _progressBar.style.display = "none"; return; }
        const pct = Math.min(100, Math.round((done / total) * 100));
        _progressBar.style.display = "block";
        _progressBar.style.width = pct + "%";
        if (pct >= 100) {
            setTimeout(() => { _progressBar.style.display = "none"; }, 600);
        }
    }

    function _stamp(url) {
        return url + (url.includes("?") ? "&" : "?") + "_t=" + Date.now();
    }

    function _prefetchNext() {
        if (queue.length === 0) return;
        const url = queue[0];
        if (prefetch.getAttribute("data-url") === url) return;
        prefetch.setAttribute("data-url", url);
        prefetch.src = _stamp(url);
        prefetch.load();
    }

    function _desiredStartBuffer() {
        return 1;
    }

    function enqueue(url) {
        if (_awaitNextChunkTimer) {
            clearTimeout(_awaitNextChunkTimer);
            _awaitNextChunkTimer = null;
        }
        queue.push(url);
        if (queue.length === 1) _prefetchNext();

        const START_BUFFER = _desiredStartBuffer();
        const total = _totalChunks || Number.MAX_SAFE_INTEGER;

        if (!playing) {
            if (queue.length >= START_BUFFER || queue.length >= total) {
                _playNext();
            } else {
                setStatus("processing", "Buffering video...");
            }
        }
    }

    function _playNext() {
        if (queue.length === 0) {
            playing = false;
            if (streamDone) {
                streamDone = false;
                processing = false;
                _totalChunks = 0;
                _doneChunks = 0;
                _clearProcessingTimer();
                _showProgress(1, 1);
                setStatus("ready", "Ready");
                _showStatic();
                return;
            }
            if (_awaitNextChunkTimer) clearTimeout(_awaitNextChunkTimer);
            _awaitNextChunkTimer = setTimeout(() => {
                if (queue.length > 0 || playing) return;
                processing = false;
                _totalChunks = 0;
                _doneChunks = 0;
                _clearProcessingTimer();
                _showProgress(1, 1);
                setStatus("ready", "Ready");
                _showStatic();
                _awaitNextChunkTimer = null;
            }, NEXT_CHUNK_GRACE_MS);
            return;
        }

        playing = true;
        const url = queue[0];

        if (!avVideo) { _playNext(); return; }

        const preUrl = prefetch.getAttribute("data-url");
        let src;
        if (preUrl === url && prefetch.readyState >= 2) {
            src = prefetch.src;
            prefetch.removeAttribute("data-url");
        } else {
            src = _stamp(url);
        }

        queue.shift();
        _prefetchNext();

        avVideo.loop = false;
        avVideo.muted = muted;
        avVideo.onended = _playNext;
        avVideo.onerror = () => {
            console.warn("[Player] error, skipping chunk");
            _playNext();
        };
        avVideo.src = src;

        const tryPlay = (m) => {
            avVideo.muted = m;
            return avVideo.play().then(() => {
                avVideo.classList.add("playing");
                avStatic && avStatic.classList.add("hidden");
                avIdle && (avIdle.style.display = "none");
                setStatus("speaking", "Speaking...");
            });
        };

        tryPlay(muted).catch(() =>
            tryPlay(true).catch(() => _playNext())
        );
    }

    function _clearQueue() {
        queue.length = 0;
        playing = false;
        streamDone = false;
        if (_awaitNextChunkTimer) {
            clearTimeout(_awaitNextChunkTimer);
            _awaitNextChunkTimer = null;
        }
        prefetch.removeAttribute("data-url");
        prefetch.src = "";
        if (avVideo) {
            avVideo.onended = null;
            avVideo.onerror = null;
            avVideo.pause();
            avVideo.removeAttribute("src");
            avVideo.load();
            avVideo.classList.remove("playing");
        }
    }

    /* ════════════════════════════════════════════════════════════════════
     * IDLE CLIP
     * ════════════════════════════════════════════════════════════════════ */
    function _playIdle(url) {
        if (!avVideo || !url) return;
        idleActive = true;
        avVideo.loop = true;
        avVideo.muted = true;
        avVideo.src = _stamp(url);
        avVideo.play().catch(() => { });
        avVideo.classList.add("playing");
        avStatic && avStatic.classList.add("hidden");
        avIdle && (avIdle.style.display = "none");
        setStatus("processing", "Thinking...");
    }

    function _stopIdle() {
        if (!idleActive) return;
        idleActive = false;
        if (avVideo) {
            avVideo.loop = false;
            avVideo.pause();
            avVideo.removeAttribute("src");
            avVideo.load();
            avVideo.classList.remove("playing");
        }
    }

    /* ════════════════════════════════════════════════════════════════════
     * UI HELPERS
     * ════════════════════════════════════════════════════════════════════ */
    function setStatus(state, text) {
        stDot && (stDot.className = state);
        stText && (stText.textContent = text);
    }

    function _showStatic() {
        if (avVideo) {
            avVideo.loop = false;
            avVideo.pause();
            avVideo.removeAttribute("src");
            avVideo.load();
            avVideo.classList.remove("playing");
        }
        if (avStatic && avStatic.complete && avStatic.naturalWidth > 0) {
            avStatic.classList.remove("hidden");
            avIdle && (avIdle.style.display = "none");
        } else {
            avStatic && avStatic.classList.add("hidden");
            avIdle && (avIdle.style.display = "flex");
        }
    }

    function addMsg(text, role) {
        if (!chatMsgs || !text) return;
        const el = document.createElement("div");
        el.className = "message " + role;
        el.textContent = text;
        chatMsgs.appendChild(el);
        chatMsgs.scrollTop = chatMsgs.scrollHeight;
    }

    function showTyping() {
        removeTyping();
        const el = document.createElement("div");
        el.id = "typing-ind";
        el.className = "typing-indicator";
        el.innerHTML = "<span></span><span></span><span></span>";
        chatMsgs && chatMsgs.appendChild(el);
        chatMsgs && (chatMsgs.scrollTop = chatMsgs.scrollHeight);
    }

    function removeTyping() {
        const el = $("typing-ind");
        el && el.remove();
    }

    function _finalizeBubble(text) {
        if (assistBubble) {
            if (text) assistBubble.textContent = text;
            assistBubble = null;
        } else if (text) {
            addMsg(text, "assistant");
        }
        chatMsgs && (chatMsgs.scrollTop = chatMsgs.scrollHeight);
    }

    /* ════════════════════════════════════════════════════════════════════
     * EVENT HANDLER
     * ════════════════════════════════════════════════════════════════════ */
    function handleEvent(data) {
        const t = data.type;

        if (t === "idle_clip") {
            data.url && _playIdle(data.url);
            return;
        }

        if (t === "video_chunk") {
            removeTyping();
            _stopIdle();
            _clearProcessingTimer();
            _doneChunks++;
            _showProgress(_doneChunks, _totalChunks || data.total || 1);
            if (data.url) enqueue(data.url);
            return;
        }

        if (t === "response_done") {
            streamDone = true;
            _totalChunks = data.total_chunks || _totalChunks || 0;
            if (!playing && queue.length === 0) {
                processing = false;
                _clearProcessingTimer();
                setStatus("ready", "Ready");
                _showStatic();
            }
            return;
        }

        if (t === "text_response") {
            removeTyping();
            _totalChunks = data.total_chunks || 0;
            _doneChunks = 0;
            if (data.user_text && !textSentLocal && !data._text_input)
                addMsg(data.user_text, "user");
            if (data.reply_text) _finalizeBubble(data.reply_text);
            if (!playing) {
                if (queue.length >= _desiredStartBuffer()) {
                    _playNext();
                } else {
                    setStatus("processing", "Generating avatar...");
                }
            }
            textSentLocal = false;
            return;
        }

        if (t === "error") {
            removeTyping();
            _stopIdle();
            _clearQueue();
            _clearProcessingTimer();
            _totalChunks = 0;
            _doneChunks = 0;
            _progressBar.style.display = "none";
            addMsg(data.error || "Error.", "system");
            processing = false;
            textSentLocal = false;
            setStatus("ready", "Ready");
            _showStatic();
            return;
        }

        // Legacy HTTP response
        if (t === "response" || data.video_url) {
            removeTyping();
            _clearProcessingTimer();
            if (data.error) {
                addMsg(data.error, "system");
                processing = false;
                setStatus("ready", "Ready");
                return;
            }
            if (data.user_text && !data._text_input) addMsg(data.user_text, "user");
            if (data.reply_text) addMsg(data.reply_text, "assistant");
            if (data.video_url) enqueue(data.video_url);
            else { processing = false; setStatus("ready", "Ready"); }
            textSentLocal = false;
        }
    }

    /* ════════════════════════════════════════════════════════════════════
     * WEBSOCKET
     * ════════════════════════════════════════════════════════════════════ */
    function connectWS() {
        if (ws && (ws.readyState === WebSocket.OPEN ||
            ws.readyState === WebSocket.CONNECTING)) return;

        const proto = location.protocol === "https:" ? "wss:" : "ws:";
        ws = new WebSocket(proto + "//" + location.host + "/ws/chat");

        ws.onopen = () => setStatus("ready", "Connected");
        ws.onclose = () => {
            setStatus("ready", "Disconnected");
            if (recording) stopRec();
            if (autoReconnect) setTimeout(connectWS, 2000);
        };
        ws.onerror = () => { };
        ws.onmessage = (e) => {
            try { handleEvent(JSON.parse(e.data)); }
            catch (err) { console.error("[WS] parse:", err); }
        };
    }

    /* ════════════════════════════════════════════════════════════════════
     * RECORDING
     * ════════════════════════════════════════════════════════════════════ */
    function _mime() {
        if (MediaRecorder.isTypeSupported("audio/webm;codecs=opus")) return "audio/webm;codecs=opus";
        if (MediaRecorder.isTypeSupported("audio/webm")) return "audio/webm";
        return "audio/ogg";
    }

    async function startRec() {
        if (processing) {
            addMsg("Please wait — still processing previous request.", "system");
            return;
        }
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    sampleRate: 16000, channelCount: 1,
                    echoCancellation: true, noiseSuppression: true,
                }
            });
            micStream = stream;
            recorder = new MediaRecorder(stream, { mimeType: _mime() });
            audioChunks = [];
            recorder.ondataavailable = (e) => { if (e.data.size > 0) audioChunks.push(e.data); };
            recorder.onstop = async () => {
                const blob = new Blob(audioChunks, { type: recorder.mimeType });
                stream.getTracks().forEach(t => t.stop());
                micStream = null;
                await sendAudio(blob);
            };
            recorder.start();
            recording = true;
            micBtn && micBtn.classList.add("recording");
            setStatus("listening", "Listening...");
        } catch (err) {
            addMsg("Microphone access denied.", "system");
            console.error("[Mic]", err);
        }
    }

    function stopRec() {
        if (!recording) return;
        if (recorder && recorder.state === "recording") recorder.stop();
        if (micStream) {
            micStream.getTracks().forEach(t => t.stop());
            micStream = null;
        }
        recording = false;
        micBtn && micBtn.classList.remove("recording");
    }

    async function sendAudio(blob) {
        if (processing) {
            addMsg("Still processing — please wait.", "system");
            return;
        }
        processing = true;
        textSentLocal = false;
        _totalChunks = 0;
        _doneChunks = 0;
        _progressBar.style.display = "none";
        setStatus("processing", "Processing...");
        showTyping();
        _startProcessingTimer();

        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(await blob.arrayBuffer());
            return;
        }
        try {
            const fd = new FormData();
            fd.append("audio", blob, "rec.webm");
            const r = await fetch("/api/chat", { method: "POST", body: fd });
            if (!r.ok) throw new Error("HTTP " + r.status);
            handleEvent(await r.json());
        } catch (err) {
            removeTyping();
            _clearProcessingTimer();
            addMsg("Connection error: " + err.message, "system");
            processing = false;
            setStatus("ready", "Ready");
        }
    }

    async function sendText() {
        const txt = (textInput && textInput.value || "").trim();
        if (!txt) return;
        if (processing) {
            addMsg("Still processing — please wait.", "system");
            return;
        }
        processing = true;
        textSentLocal = true;
        _totalChunks = 0;
        _doneChunks = 0;
        _progressBar.style.display = "none";
        addMsg(txt, "user");
        if (textInput) textInput.value = "";
        setStatus("processing", "Processing...");
        showTyping();
        _startProcessingTimer();

        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "text", text: txt }));
            return;
        }
        try {
            const r = await fetch("/api/chat?text=" + encodeURIComponent(txt), { method: "POST" });
            if (!r.ok) throw new Error("HTTP " + r.status);
            handleEvent(await r.json());
        } catch (err) {
            removeTyping();
            _clearProcessingTimer();
            addMsg("Send failed: " + err.message, "system");
            processing = false;
            textSentLocal = false;
            setStatus("ready", "Ready");
        }
    }

    /* ════════════════════════════════════════════════════════════════════
     * CONTROLS
     * ════════════════════════════════════════════════════════════════════ */
    function toggleMute() {
        muted = !muted;
        if (avVideo) avVideo.muted = muted;
        prefetch.muted = muted;
        speakerBtn && speakerBtn.classList.toggle("muted", muted);
    }

    function toggleChat() {
        const open = chatPanel && chatPanel.classList.contains("chat-open");
        if (open) {
            chatPanel.classList.replace("chat-open", "chat-closed");
            appRoot && appRoot.classList.add("chat-collapsed");
        } else {
            chatPanel && chatPanel.classList.replace("chat-closed", "chat-open");
            appRoot && appRoot.classList.remove("chat-collapsed");
        }
    }

    function endCall() {
        stopRec();
        autoReconnect = false;
        if (ws) { ws.close(); ws = null; }
        _clearQueue();
        _clearProcessingTimer();
        idleActive = false;
        textSentLocal = false;
        assistBubble = null;
        processing = false;
        _totalChunks = 0;
        _doneChunks = 0;
        _progressBar.style.display = "none";
        _showStatic();
        chatMsgs && (chatMsgs.innerHTML = "");
        addMsg("Call ended.", "system");
        setStatus("ready", "Disconnected");
    }

    async function waitForReady() {
        setStatus("processing", "Loading models...");
        for (let i = 0; i < 60; i++) {
            try {
                const r = await fetch("/api/preload-status");
                if (r.ok) {
                    const s = await r.json();
                    if (s.ready) {
                        setStatus("ready", "Avatar ready");
                        return;
                    }
                    if (s.wav2lip_loaded && !s.liveportrait_loaded)
                        setStatus("processing", "Loading LivePortrait...");
                    else if (!s.wav2lip_loaded)
                        setStatus("processing", "Loading Wav2Lip...");
                }
            } catch (_) { }
            await new Promise(res => setTimeout(res, 1200));
        }
        setStatus("ready", "Ready");
    }

    /* ════════════════════════════════════════════════════════════════════
     * EVENT LISTENERS
     * ════════════════════════════════════════════════════════════════════ */
    micBtn && micBtn.addEventListener("click", () => {
        if (!ws || ws.readyState === WebSocket.CLOSED ||
            ws.readyState === WebSocket.CLOSING) {
            autoReconnect = true;
            connectWS();
        }
        recording ? stopRec() : startRec();
    });

    endBtn && endBtn.addEventListener("click", endCall);
    chatToggle && chatToggle.addEventListener("click", toggleChat);
    scrollUp && scrollUp.addEventListener("click",
        () => chatMsgs && chatMsgs.scrollTo({ top: 0, behavior: "smooth" }));
    scrollDown && scrollDown.addEventListener("click",
        () => chatMsgs && chatMsgs.scrollTo({ top: chatMsgs.scrollHeight, behavior: "smooth" }));
    speakerBtn && speakerBtn.addEventListener("click", toggleMute);
    chatBtn && chatBtn.addEventListener("click", toggleChat);
    sendBtn && sendBtn.addEventListener("click", sendText);
    textInput && textInput.addEventListener("keydown", e => {
        if (e.key === "Enter") { e.preventDefault(); sendText(); }
    });

    if (avStatic) {
        avStatic.onerror = () => {
            avStatic.classList.add("hidden");
            avIdle && (avIdle.style.display = "flex");
        };
        avStatic.onload = () => {
            avStatic.classList.remove("hidden");
            avIdle && (avIdle.style.display = "none");
        };
    }

    /* ════════════════════════════════════════════════════════════════════
     * INIT
     * ════════════════════════════════════════════════════════════════════ */
    _showStatic();
    addMsg("Hello! Click the microphone or type a message.", "system");
    waitForReady();
    autoReconnect = true;
    connectWS();

})();
