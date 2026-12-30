; Put dist\CytoMAP into an installer: iscc packaging\windows.iss, from backend\
[Setup]
AppId=org.cytomap.app
AppName=CytoMAP
AppVersion={#AppVersion}
DefaultDirName={autopf}\CytoMAP
DefaultGroupName=CytoMAP
; Installing for one person needs no administrator.
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\CytoMAP.exe
OutputDir=..\dist
OutputBaseFilename=CytoMAP-Windows-Setup
Compression=lzma2

[Tasks]
Name: desktopicon; Description: "Put an icon on the desktop"

[InstallDelete]
; Parts of an earlier version must not mix with this one.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\CytoMAP\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\CytoMAP"; Filename: "{app}\CytoMAP.exe"
Name: "{autodesktop}\CytoMAP"; Filename: "{app}\CytoMAP.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\CytoMAP.exe"; Description: "Open CytoMAP"; Flags: postinstall nowait skipifsilent
