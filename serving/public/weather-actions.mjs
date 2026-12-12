// The device accepts weather operations only. Each destination is fixed on the Jetson.
export const weatherActions = Object.freeze({
  forecast: ["POST", "/api/forecast?version=2"],
  observationStatus: ["GET", "/api/observations/status"],
  observationGrid: ["GET", "/api/observation-grid"],
  recordObservation: ["POST", "/api/observations"],
  stormReplay: ["GET", "/api/history"],
  reminderKey: ["GET", "/api/push/key"],
  enableReminder: ["POST", "/api/push/subscribe"],
  disableReminder: ["POST", "/api/push/unsubscribe"]
});
