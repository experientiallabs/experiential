// Exp Desktop Crew native helper for macOS. Built from this file by scripts/build.mjs with the
// system's swiftc; links only Apple frameworks. It speaks JSON lines on stdin and stdout:
//   out: {"type":"ready","version":1}            once, at start
//   out: {"type":"flags","flags":["control",...]} whenever the held modifier keys change
//   in:  {"id":1,"cmd":"ping"|"permissions"|"pointer"|"element"|"press"|"input", ...}
//   out: {"id":1,"ok":true,...} or {"id":1,"ok":false,"error":"..."}
// Modifier state is read with CGEventSource.flagsState, which needs no permission. Input events
// need the app's Accessibility permission; macOS attributes them to the app that started us.
import AppKit
import CoreGraphics
import Foundation

let out = FileHandle.standardOutput
let lock = NSLock()
func send(_ object: [String: Any]) {
  guard let data = try? JSONSerialization.data(withJSONObject: object) else { return }
  lock.lock(); out.write(data); out.write("\n".data(using: .utf8)!); lock.unlock()
}

func modifierNames(_ flags: CGEventFlags) -> [String] {
  var names: [String] = []
  if flags.contains(.maskControl) { names.append("control") }
  if flags.contains(.maskAlternate) { names.append("option") }
  if flags.contains(.maskShift) { names.append("shift") }
  if flags.contains(.maskCommand) { names.append("cmd") }
  if flags.contains(.maskSecondaryFn) { names.append("fn") }
  return names
}

func number(_ value: Any?) -> Double? { (value as? NSNumber)?.doubleValue }
func post(_ event: CGEvent?) { event?.post(tap: .cghidEventTap) }
func mouse(_ type: CGEventType, _ x: Double, _ y: Double, _ button: CGMouseButton) -> CGEvent? {
  CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: CGPoint(x: x, y: y), mouseButton: button)
}
func pause(_ ms: UInt32) { usleep(ms * 1000) }

func perform(_ action: [String: Any]) throws {
  guard let kind = action["kind"] as? String else { throw NSError(domain: "input", code: 1, userInfo: [NSLocalizedDescriptionKey: "No action."]) }
  let x = number(action["x"]) ?? 0, y = number(action["y"]) ?? 0
  switch kind {
  case "move":
    post(mouse(.mouseMoved, x, y, .left))
  case "click":
    let name = action["button"] as? String ?? "left"
    let (downType, upType, button): (CGEventType, CGEventType, CGMouseButton) =
      name == "right" ? (.rightMouseDown, .rightMouseUp, .right) : name == "middle" ? (.otherMouseDown, .otherMouseUp, .center) : (.leftMouseDown, .leftMouseUp, .left)
    let count = Int(number(action["count"]) ?? 1)
    post(mouse(.mouseMoved, x, y, button)); pause(30)
    for click in 1...max(1, min(3, count)) {
      let down = mouse(downType, x, y, button); down?.setIntegerValueField(.mouseEventClickState, value: Int64(click)); post(down)
      let up = mouse(upType, x, y, button); up?.setIntegerValueField(.mouseEventClickState, value: Int64(click)); post(up)
      pause(40)
    }
  case "drag":
    let x2 = number(action["x2"]) ?? x, y2 = number(action["y2"]) ?? y
    post(mouse(.mouseMoved, x, y, .left)); pause(30)
    post(mouse(.leftMouseDown, x, y, .left))
    for step in 1...12 {
      pause(16)
      post(mouse(.leftMouseDragged, x + (x2 - x) * Double(step) / 12, y + (y2 - y) * Double(step) / 12, .left))
    }
    post(mouse(.leftMouseUp, x2, y2, .left))
  case "scroll":
    post(mouse(.mouseMoved, x, y, .left)); pause(30)
    let dx = Int32(number(action["dx"]) ?? 0), dy = Int32(number(action["dy"]) ?? 0)
    post(CGEvent(scrollWheelEvent2Source: nil, units: .pixel, wheelCount: 2, wheel1: -dy, wheel2: -dx, wheel3: 0))
  case "key":
    let code = CGKeyCode(number(action["code"]) ?? 0)
    var flags = CGEventFlags()
    for name in action["modifiers"] as? [String] ?? [] {
      switch name { case "cmd": flags.insert(.maskCommand); case "shift": flags.insert(.maskShift); case "option": flags.insert(.maskAlternate); case "control": flags.insert(.maskControl); default: break }
    }
    let down = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: true); down?.flags = flags; post(down)
    let up = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: false); up?.flags = flags; post(up)
  case "type":
    // Unicode text, one character per event pair: reaches every app without touching the clipboard.
    for scalar in (action["text"] as? String ?? "").utf16 {
      var unit = scalar
      let down = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: true); down?.keyboardSetUnicodeString(stringLength: 1, unicodeString: &unit); post(down)
      let up = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: false); up?.keyboardSetUnicodeString(stringLength: 1, unicodeString: &unit); post(up)
      pause(4)
    }
  default:
    throw NSError(domain: "input", code: 2, userInfo: [NSLocalizedDescriptionKey: "Unknown input action."])
  }
}

/** The accessibility element under a point: its app, role and name, so a bot knows what the user pointed at. */
func element(at x: Double, _ y: Double) -> [String: Any] {
  var found: AXUIElement?
  guard AXUIElementCopyElementAtPosition(AXUIElementCreateSystemWide(), Float(x), Float(y), &found) == .success, let item = found else { return [:] }
  func text(_ attribute: String) -> String? {
    var value: CFTypeRef?
    guard AXUIElementCopyAttributeValue(item, attribute as CFString, &value) == .success, let string = value as? String, !string.isEmpty else { return nil }
    return String(string.prefix(200))
  }
  var pid: pid_t = 0
  AXUIElementGetPid(item, &pid)
  var result: [String: Any] = [:]
  if let app = NSRunningApplication(processIdentifier: pid)?.localizedName { result["app"] = app }
  if let role = text(kAXRoleDescriptionAttribute as String) ?? text(kAXRoleAttribute as String) { result["role"] = role }
  if let name = text(kAXTitleAttribute as String) ?? text(kAXDescriptionAttribute as String) { result["name"] = name }
  if let value = text(kAXValueAttribute as String) { result["value"] = value }
  return result
}

/** Presses a control under a point through accessibility, without moving the user's pointer. False when there is nothing to press. */
func press(at x: Double, _ y: Double) -> Bool {
  var found: AXUIElement?
  guard AXUIElementCopyElementAtPosition(AXUIElementCreateSystemWide(), Float(x), Float(y), &found) == .success, let item = found else { return false }
  var role: CFTypeRef?
  AXUIElementCopyAttributeValue(item, kAXRoleAttribute as CFString, &role)
  let pressable = ["AXButton", "AXCheckBox", "AXRadioButton", "AXMenuItem", "AXMenuBarItem", "AXLink", "AXPopUpButton", "AXDisclosureTriangle", "AXTab"]
  guard let name = role as? String, pressable.contains(name) else { return false }
  var actions: CFArray?
  guard AXUIElementCopyActionNames(item, &actions) == .success, let list = actions as? [String], list.contains(kAXPressAction as String) else { return false }
  return AXUIElementPerformAction(item, kAXPressAction as CFString) == .success
}

func answer(_ line: String) {
  guard let data = line.data(using: .utf8), let request = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any], let id = request["id"] else { return }
  switch request["cmd"] as? String {
  case "ping": send(["id": id, "ok": true])
  case "permissions":
    send(["id": id, "ok": true, "accessibility": AXIsProcessTrusted(), "screen": CGPreflightScreenCaptureAccess()])
  case "pointer":
    let location = CGEvent(source: nil)?.location ?? .zero
    send(["id": id, "ok": true, "x": location.x, "y": location.y])
  case "element":
    guard AXIsProcessTrusted() else { send(["id": id, "ok": false, "error": "Accessibility is not allowed for this app."]); return }
    var reply = element(at: number(request["x"]) ?? 0, number(request["y"]) ?? 0)
    reply["id"] = id; reply["ok"] = true
    send(reply)
  case "press":
    guard AXIsProcessTrusted() else { send(["id": id, "ok": false, "error": "Accessibility is not allowed for this app."]); return }
    send(["id": id, "ok": true, "pressed": press(at: number(request["x"]) ?? 0, number(request["y"]) ?? 0)])
  case "input":
    guard AXIsProcessTrusted() else { send(["id": id, "ok": false, "error": "Accessibility is not allowed for this app."]); return }
    do { try perform(request["action"] as? [String: Any] ?? [:]); send(["id": id, "ok": true]) }
    catch { send(["id": id, "ok": false, "error": error.localizedDescription]) }
  default: send(["id": id, "ok": false, "error": "Unknown command."])
  }
}

send(["type": "ready", "version": 1])
let input = DispatchQueue(label: "stdin")
input.async {
  while let line = readLine(strippingNewline: true) { answer(line) }
  exit(0)
}
var last: [String] = []
let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.main)
timer.schedule(deadline: .now(), repeating: .milliseconds(25))
timer.setEventHandler {
  let names = modifierNames(CGEventSource.flagsState(.combinedSessionState))
  if names != last { last = names; send(["type": "flags", "flags": names]) }
}
timer.resume()
dispatchMain()
