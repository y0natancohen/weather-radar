"use strict";

(() => {
  let latest;
  let clockOffset = 0;
  let grid;
  let gridUnavailable = false;
  let statusUnavailable = false;
  let writing = false;
  let statusVersion = 0;
  let locating = false;
  let lastOwnPhoneTag = null;
  const prefix = "pending-rain-tag/";
  const pending = new Map();
  const rejected = new Map();
  const memoryOnly = new Set();
  const conditions = byId("conditions");
  const tagMessage = byId("tag-message");
  const retry = byId("retry-tag");
  const discard = byId("discard-tag");
  const count = byId("pending-count");

  async function api(path, payload) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 12000);
    try {
      const options = {cache:"no-store", signal:controller.signal};
      if (payload !== undefined) {
        options.method = "POST";
        options.headers = {"Content-Type":"application/json"};
        options.body = JSON.stringify(payload);
      }
      const response = await fetch(path, options);
      checkOwnerSession(response);
      const result = await response.json();
      if (!response.ok) {
        const error = new Error(result.error?.message || "The server could not complete the request.");
        error.status = response.status;
        throw error;
      }
      return result;
    } finally {
      clearTimeout(timeout);
    }
  }

  function setMessage(text, error = false) {
    tagMessage.textContent = text;
    tagMessage.classList.toggle("error", error);
  }

  function renderQueue() {
    const size = pending.size;
    count.hidden = size === 0;
    if (size) {
      count.textContent = size + (size === 1 ? " tag pending." : " tags pending.") +
        (memoryOnly.size ? " Browser storage is unavailable. Keep this page open to retry." : "");
    }
    retry.hidden = size === 0 || writing;
    discard.hidden = !rejected.size || writing;
    if (rejected.size) {
      const [id, reason] = rejected.entries().next().value;
      const tag = pending.get(id);
      discard.dataset.id = id;
      if (tag) {
        const label = tag.condition + " at " + clock.format(new Date(tag.observed_at));
        discard.textContent = "Discard rejected tag (" + label + ")";
        count.textContent += " Server rejected " + label + ". " + reason;
      }
    }
  }

  function enqueue(tag) {
    pending.set(tag.id, tag);
    try {
      // A key per tap prevents a second tab overwriting unsent observations.
      localStorage.setItem(prefix + tag.id, JSON.stringify(tag));
    } catch {
      memoryOnly.add(tag.id);
    }
    renderQueue();
  }

  function removePending(id) {
    if (!memoryOnly.has(id)) localStorage.removeItem(prefix + id);
    pending.delete(id);
    rejected.delete(id);
    memoryOnly.delete(id);
    renderQueue();
  }

  function updateStatus(data) {
    latest = data.latest;
    statusUnavailable = false;
    clockOffset = data.server_time - Date.now();
    renderStatus();
  }

  function cellKey(location) {
    const {west,east,north,south,image_size:size} = grid;
    const {latitude,longitude} = location;
    if (longitude < west || longitude >= east || latitude <= south || latitude > north) return null;
    const mercator = (lat) => Math.asinh(Math.tan(lat * Math.PI / 180));
    const x = Math.floor((longitude-west)/(east-west)*size);
    const y = Math.floor((mercator(north)-mercator(latitude))/(mercator(north)-mercator(south))*size);
    return x + "," + y;
  }

  function atSelectedPlace() {
    if (latest.place !== place) return false;
    if (place === "home") return true;
    if (!lastPhoneFix || Date.now() - lastPhoneFix.fix_at > 90000 || !grid) return false;
    const here = cellKey(lastPhoneFix);
    if (here !== null) return here === latest.radar_cell;
    return latest.id === lastOwnPhoneTag?.id && latest.radar_cell === null &&
      lastOwnPhoneTag.location.latitude === lastPhoneFix.latitude &&
      lastOwnPhoneTag.location.longitude === lastPhoneFix.longitude;
  }

  function renderStatus() {
    const now = Date.now() + clockOffset;
    const state = byId("tag-state");
    const destination = place === "home" ? "Home" : "Phone location";
    byId("observation-place").textContent = destination;
    let active = null;
    let text = "No data";
    let soon = false;
    if (statusUnavailable) {
      text = "Last tag unavailable. You can still submit a tag.";
    } else if (latest === undefined) {
      text = "Checking last tag…";
    } else if (latest?.condition === "no data") {
      text = "No data · Tagging ended at " + localTime(latest.observed_at, new Date(now));
    } else if (latest) {
      const matches = atSelectedPlace();
      const age = Math.max(0, Math.floor((now - latest.observed_at)/60000));
      const elapsed = age ? age + " min ago" : "just now";
      if (matches && now < latest.expires_at) {
        active = latest.condition;
        const minutes = Math.ceil((latest.expires_at - now)/60000);
        soon = minutes <= 5;
        text = classNames.find(n => n.toLowerCase() === active) + " · Tagged " + elapsed + " · " + minutes + " min left";
      } else if (matches) {
        text = "No data · Last tagged " + elapsed;
      } else {
        const sourcePlace = latest.place === "home" ? "Home" : "the recorded phone location";
        text = "No data here · Last tagged " + latest.condition + " at " + sourcePlace + " " + elapsed;
        if (place === "current" && latest.place === "current" && (!grid || !lastPhoneFix || Date.now()-lastPhoneFix.fix_at > 90000)) {
          const reason = gridUnavailable ? "Location match unavailable" : "Current position unconfirmed";
          text = reason + " · Last tagged " + latest.condition + " " + elapsed;
        }
        if (now < latest.expires_at) {
          const minutes = Math.ceil((latest.expires_at-now)/60000);
          text += " · " + minutes + " min left there";
          soon = minutes <= 5;
        }
      }
    }
    if (state.textContent !== text) state.textContent = text;
    state.classList.toggle("expiring", soon);
    for (const button of conditions.children) {
      button.setAttribute("aria-pressed", String(button.value === active));
      button.disabled = locating && button.value !== "no data";
    }
  }

  async function refreshStatus() {
    if (document.hidden || writing) return;
    const version = ++statusVersion;
    try {
      const data = await api("/api/observations/status");
      if (version === statusVersion) updateStatus(data);
    } catch {
      if (version === statusVersion) {
        statusUnavailable = true;
        renderStatus();
      }
    }
  }

  async function flushQueue() {
    if (writing || !pending.size) return;
    writing = true;
    ++statusVersion;
    renderQueue();
    try {
      while (true) {
        const [tag] = [...pending.values()].filter(entry => !rejected.has(entry.id))
          .sort((a,b) => a.observed_at - b.observed_at || a.id.localeCompare(b.id));
        if (!tag) break;
        setMessage("Saving…");
        try {
          const response = await api("/api/observations", tag);
          if (response.receipt?.id !== tag.id) throw new Error("The server did not confirm this tag.");
          if (response.receipt.place === "current") lastOwnPhoneTag = tag;
          updateStatus(response);
          removePending(tag.id);
          setMessage("Saved at " + clock.format(new Date(response.receipt.observed_at)) + ".");
        } catch (error) {
          if (error.status === 400 || error.status === 409) {
            if (pending.has(tag.id)) rejected.set(tag.id, error.message);
            continue;
          }
          const reason = error.name === "AbortError" || error instanceof TypeError
            ? "Check your connection." : error.message;
          setMessage("Save unconfirmed. " + reason, true);
          break;
        }
      }
    } finally {
      writing = false;
      if (rejected.size) setMessage("A tag needs your attention.", true);
      renderQueue();
      renderStatus();
    }
  }

  async function sendTag(condition) {
    const target = place;
    const tappedAt = Date.now() + clockOffset;
    let location = null;
    if (condition !== "no data") {
      if (target === "home") location = {place:"home"};
      else {
        locating = true;
        renderStatus();
        setMessage("Getting your phone location…");
        try {
          const fix = await getLocation(true);
          if (place !== target) throw new Error("Location selection changed. Tap the condition again.");
          location = {...fix, fix_at: Math.round(fix.fix_at + clockOffset)};
        } catch (error) {
          setMessage(error.message, true);
          return;
        } finally {
          locating = false;
          renderStatus();
        }
      }
    }
    enqueue({id:crypto.randomUUID(), condition, observed_at:tappedAt, location});
    await flushQueue();
  }

  for (const [i, name] of [...classNames, "No data"].entries()) {
    const button = element("button");
    button.type = "button";
    button.value = name.toLowerCase();
    if (i < colors.length) {
      const dot = element("span", undefined, "key " + colors[i]);
      dot.setAttribute("aria-hidden", "true");
      button.append(dot);
    }
    button.append(document.createTextNode(name));
    button.addEventListener("click", () => sendTag(button.value));
    conditions.append(button);
  }
  try {
    for (const key of Object.keys(localStorage).filter(key => key.startsWith(prefix))) {
      const tag = JSON.parse(localStorage.getItem(key));
      pending.set(tag.id, tag);
    }
  } catch {
    setMessage("Couldn’t read saved pending tags on this device.", true);
  }
  renderQueue();
  window.addEventListener("storage", event => {
    if (!event.key?.startsWith(prefix)) return;
    const id = event.key.slice(prefix.length);
    if (event.newValue === null) {
      pending.delete(id);
      rejected.delete(id);
    } else {
      pending.set(id, JSON.parse(event.newValue));
    }
    renderQueue();
  });
  retry.addEventListener("click", () => {
    rejected.clear();
    flushQueue();
  });
  discard.addEventListener("click", () => {
    removePending(discard.dataset.id);
    setMessage("Rejected tag discarded.");
  });
  window.addEventListener("online", flushQueue);
  byId("home").addEventListener("click", renderStatus);
  byId("current").addEventListener("click", renderStatus);

  async function refreshView() {
    if (document.hidden) return;
    if (!grid) {
      try {
        grid = await api("/api/observation-grid");
        gridUnavailable = false;
      } catch {
        gridUnavailable = true;
      }
    }
    await flushQueue();
    await refreshStatus();
  }
  renderStatus();
  refreshView();
  document.addEventListener("visibilitychange", refreshView);
  window.addEventListener("pageshow", refreshView);
  setInterval(() => { if (!document.hidden && latest !== undefined) renderStatus(); }, 1000);
  setInterval(refreshView, 30000);

  const reminder = byId("expiry-reminder");
  const info = byId("reminder-info");
  let registration;
  let subscription;
  let publicKey;

  function describeReminder(text, error = false) {
    info.textContent = text;
    info.classList.toggle("error", error);
  }

  async function setupReminder() {
    const appleMobile = /iPad|iPhone|iPod/.test(navigator.userAgent) ||
      (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
    const installed = window.matchMedia("(display-mode: standalone)").matches || navigator.standalone;
    if (appleMobile && !installed) {
      describeReminder("On iPhone or iPad, add this page to your Home Screen and open it there to enable reminders.");
      return;
    }
    if (!("serviceWorker" in navigator && "PushManager" in window && "Notification" in window)) {
      describeReminder("This browser doesn’t support push reminders.");
      return;
    }
    try {
      await navigator.serviceWorker.register("/sw.js");
      registration = await navigator.serviceWorker.ready;
      subscription = await registration.pushManager.getSubscription();
      const config = await api("/api/push/key");
      const key = atob(config.public_key.replace(/-/g, "+").replace(/_/g, "/"));
      publicKey = Uint8Array.from(key, char => char.charCodeAt(0));
      if (subscription) await api("/api/push/subscribe", subscription.toJSON());
      reminder.checked = Boolean(subscription);
      reminder.disabled = false;
    } catch {
      describeReminder("Couldn’t load reminders. Reload this page to try again.", true);
    }
  }

  reminder.addEventListener("change", async () => {
    const enable = reminder.checked;
    reminder.disabled = true;
    try {
      if (enable) {
        const permission = await Notification.requestPermission();
        if (permission !== "granted") throw new Error("Allow notifications in your browser or device settings to enable reminders.");
        subscription = await registration.pushManager.subscribe({applicationServerKey: publicKey, userVisibleOnly:true});
        await api("/api/push/subscribe", subscription.toJSON());
      } else if (subscription) {
        await api("/api/push/unsubscribe", {endpoint: subscription.endpoint});
        await subscription.unsubscribe();
        subscription = null;
      }
      describeReminder(enable ? "Expiry reminders enabled on this device." : "Expiry reminders turned off.");
    } catch (error) {
      reminder.checked = !enable;
      describeReminder(error.message || "Couldn’t change the reminder. Try again.", true);
    } finally {
      reminder.disabled = false;
    }
  });
  setupReminder();
})();
