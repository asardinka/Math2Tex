[Setup]
AppId=Math2Tex.Console
AppName=Math2Tex
AppVersion=1.1.0
DefaultDirName={localappdata}\Programs\Math2Tex
DisableDirPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
UninstallDisplayIcon={app}\math2tex.exe
ChangesEnvironment=yes
OutputBaseFilename=Math2Tex-Setup

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "addtopath"; Description: "Добавить команду math2tex в PATH"

[Files]
Source: "math2tex.exe"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{userprograms}\Math2Tex"; Filename: "{app}\math2tex.exe"; WorkingDir: "{app}"

[Code]
const
  SettingsKey = 'Software\Math2Tex';
  PathMarker = 'PathAddedBySetup';

function WithoutPathEntry(const PathValue, Directory: String): String;
var
  Entries: String;
  EntryStart, EntryEnd: Integer;
begin
  Result := PathValue;
  Entries := PathValue + ';';
  EntryStart := 1;
  for EntryEnd := 1 to Length(Entries) do begin
    if Entries[EntryEnd] <> ';' then
      Continue;
    if SameText(RemoveBackslashUnlessRoot(RemoveQuotes(Trim(Copy(Entries, EntryStart, EntryEnd - EntryStart)))), Directory) then begin
      if EntryStart = 1 then
        Delete(Result, 1, EntryEnd)
      else
        Delete(Result, EntryStart - 1, EntryEnd - EntryStart + 1);
      Exit;
    end;
    EntryStart := EntryEnd + 1;
  end;
end;

procedure RemoveOwnedPath;
var
  Directory, CurrentPath, UpdatedPath: String;
begin
  if not RegQueryStringValue(HKCU, SettingsKey, PathMarker, Directory) then
    Exit;
  if RegQueryStringValue(HKCU, 'Environment', 'Path', CurrentPath) then begin
    UpdatedPath := WithoutPathEntry(CurrentPath, Directory);
    if (UpdatedPath <> CurrentPath) and
       (not RegWriteExpandStringValue(HKCU, 'Environment', 'Path', UpdatedPath)) then begin
      Log('Failed to remove the Math2Tex entry from PATH.');
      Exit;
    end;
  end;
  RegDeleteValue(HKCU, SettingsKey, PathMarker);
  RegDeleteKeyIfEmpty(HKCU, SettingsKey);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Directory, CurrentPath, UpdatedPath: String;
begin
  if CurStep <> ssPostInstall then
    Exit;
  if not WizardIsTaskSelected('addtopath') then begin
    RemoveOwnedPath;
    Exit;
  end;

  Directory := ExpandConstant('{app}');
  CurrentPath := '';
  RegQueryStringValue(HKCU, 'Environment', 'Path', CurrentPath);
  if WithoutPathEntry(CurrentPath, Directory) <> CurrentPath then
    Exit;
  UpdatedPath := Directory;
  if CurrentPath <> '' then
    UpdatedPath := CurrentPath + ';' + Directory;

  if RegWriteStringValue(HKCU, SettingsKey, PathMarker, Directory) then begin
    if RegWriteExpandStringValue(HKCU, 'Environment', 'Path', UpdatedPath) then
      Exit;
    RegDeleteValue(HKCU, SettingsKey, PathMarker);
    RegDeleteKeyIfEmpty(HKCU, SettingsKey);
  end;
  SuppressibleMsgBox('Не удалось добавить Math2Tex в PATH. Клиент можно открыть из папки установки.', mbError, MB_OK, IDOK);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
    RemoveOwnedPath;
end;
