[Setup]
AppName=Clipper
AppVersion=0.1
DefaultDirName={localappdata}\Programs\Clipper
PrivilegesRequired=lowest
OutputBaseFilename=ClipperSetup
ArchitecturesInstallIn64BitMode=x64compatible

[Files]
Source: "dist\Clipper\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{userprograms}\Clipper"; Filename: "{app}\Clipper.exe"
Name: "{userdesktop}\Clipper"; Filename: "{app}\Clipper.exe"

[Run]
Filename: "{app}\Clipper.exe"; Description: "Open Clipper"; Flags: postinstall nowait skipifsilent
