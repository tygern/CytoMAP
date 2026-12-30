#!/bin/sh
# Put dist/CytoMAP.app into a disk image: packaging/macos.sh, from backend/
set -eu
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
cp -R dist/CytoMAP.app "$folder/"
ln -s /Applications "$folder/Applications"
cp ../docs/first-open-macos.txt "$folder/Read me first.txt"
hdiutil create -quiet -ov -volname CytoMAP -format UDZO -srcfolder "$folder" dist/CytoMAP-macOS.dmg
echo "Made dist/CytoMAP-macOS.dmg"
