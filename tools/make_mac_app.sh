#!/bin/bash
# Build HowsItGo.app: double-click it (or click it in the Dock) to start the server and open the page.
# If the server is already running it asks whether to open the page or stop the server.
#   tools/make_mac_app.sh [destination folder]     # default: ~/Applications
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$HOME/Applications}"
APP="$DEST/HowsItGo.app"
CTL="$ROOT/tools/server_ctl.sh"
mkdir -p "$DEST"
TMP="$(mktemp -d)"
cat > "$TMP/app.applescript" <<OSA
on run
	set ctl to quoted form of "$CTL"
	try
		set state to do shell script ctl & " status"
	on error msg
		display dialog "HowsItGo can't reach its folder. In System Settings > Privacy & Security > Files and Folders, allow HowsItGo, then try again." & return & return & msg buttons {"OK"} default button "OK" with title "HowsItGo?" with icon stop
		return
	end try
	if state is "running" then
		set choice to button returned of (display dialog "HowsItGo? is running." buttons {"Stop server", "Open"} default button "Open" with title "HowsItGo?")
		if choice is "Stop server" then
			do shell script ctl & " stop"
			display notification "The server has stopped." with title "HowsItGo?"
			return
		end if
	else
		try
			do shell script ctl & " start"
		on error msg
			display dialog msg buttons {"OK"} default button "OK" with title "HowsItGo? could not start" with icon stop
			return
		end try
	end if
	open location "http://127.0.0.1:8000"
end run
OSA
rm -rf "$APP"
osacompile -o "$APP" "$TMP/app.applescript"
# App icon from the web app's icon
mkdir "$TMP/icon.iconset"
for s in 16 32 128 256 512; do
  sips -z $s $s "$ROOT/static/icons/icon-512.png" --out "$TMP/icon.iconset/icon_${s}x${s}.png" >/dev/null
  d=$((s * 2)); [ $d -le 512 ] && sips -z $d $d "$ROOT/static/icons/icon-512.png" --out "$TMP/icon.iconset/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$TMP/icon.iconset" -o "$APP/Contents/Resources/applet.icns"
# A bundle id lets macOS ask (once) for access to the folder the project is in, e.g. Desktop or Documents.
PL="$APP/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleName HowsItGo" "$PL"
/usr/libexec/PlistBuddy -c "Add :CFBundleIdentifier string local.howsitgo.launcher" "$PL"
for k in NSDesktopFolderUsageDescription NSDocumentsFolderUsageDescription NSDownloadsFolderUsageDescription; do
  /usr/libexec/PlistBuddy -c "Add :$k string HowsItGo needs its own folder to start the server and keep your songs." "$PL"
done
codesign --force --deep -s - "$APP" 2>/dev/null || true
touch "$APP"
rm -rf "$TMP"
echo "Made $APP"
