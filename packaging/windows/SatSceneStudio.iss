#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

#ifndef SourceDir
  #error SourceDir must be supplied by the Windows build script.
#endif

#ifndef UvExe
  #error UvExe must be supplied by the Windows build script.
#endif

#ifndef InstallScript
  #error InstallScript must be supplied by the Windows build script.
#endif

#ifndef OutputDir
  #error OutputDir must be supplied by the Windows build script.
#endif

[Setup]
AppId={{9A31C6BA-6F29-4F02-9D67-7A69E0E71A02}
AppName=SatScene Studio
AppVersion={#AppVersion}
AppPublisher=SatScene
DefaultDirName={localappdata}\Programs\SatScene Studio
DefaultGroupName=SatScene Studio
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
OutputDir={#OutputDir}
OutputBaseFilename=SatSceneStudio-{#AppVersion}-windows-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName=SatScene Studio

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}\source"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#UvExe}"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#InstallScript}"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\SatScene Studio"; Filename: "{app}\.venv\Scripts\satscene-studio-desktop.exe"; WorkingDir: "{app}\source"; Comment: "Local-first satellite imagery analysis"
Name: "{autodesktop}\SatScene Studio"; Filename: "{app}\.venv\Scripts\satscene-studio-desktop.exe"; WorkingDir: "{app}\source"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Run]
Filename: "{app}\.venv\Scripts\satscene-studio-desktop.exe"; Description: "Launch SatScene Studio"; WorkingDir: "{app}\source"; Flags: postinstall nowait skipifsilent

[Code]
procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
  PowerShellPath: String;
  Parameters: String;
begin
  if CurStep = ssPostInstall then
  begin
    PowerShellPath := ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe');
    Parameters := '-NoProfile -ExecutionPolicy Bypass -File "' +
      ExpandConstant('{app}\InstallDependencies.ps1') + '"';
    if not Exec(PowerShellPath, Parameters, ExpandConstant('{app}'),
      SW_SHOW, ewWaitUntilTerminated, ResultCode) then
      RaiseException('Could not start the package installer.');
    if ResultCode <> 0 then
      RaiseException('Package installation failed. Check the installer output and retry.');
  end;
end;
