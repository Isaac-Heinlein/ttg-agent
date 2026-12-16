; ============================================================
; TTG Agent 安装脚本（Inno Setup 6 语法）
; 编译：& "C:\Users\15659\Tools\Inno\ISCC.exe" packaging\installer.iss
; 按用户安装（免管理员）；卸载时干净移除用户 PATH 并广播 WM_SETTINGCHANGE。
; 注意：ChineseSimplified.isl 为非官方中文翻译，需预先放入 ISCC 安装目录的 Languages\。
; 卸载默认保留用户数据：%LOCALAPPDATA%\TTG Agent 不在安装目录内，天然保留，不写 [UninstallDelete]。
; ============================================================

#define MyAppName "TTG Agent"
#define MyAppVersion "0.1.0"
#define MyAppPublisher "TTG"
#define MyAppExeName "TTG Agent.exe"

[Setup]
; 固定 AppId：升级/卸载识别同一应用，勿改
AppId={{7C4E9A20-5B8D-4F31-9E6A-2D0C8B4F1A35}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\TTG Agent
PrivilegesRequired=lowest
WizardStyle=modern
DisableProgramGroupPage=yes
Compression=lzma2/max
SolidCompression=yes
OutputDir=..\dist\installer
OutputBaseFilename=TTG-Agent-Setup-0.1.0
SetupIconFile=icon\ttg.ico
UninstallDisplayIcon={app}\TTG Agent.exe
; 标准页齐全：欢迎 / 安装路径 / 附加任务 / 准备安装 / 完成（许可页可无，省略）
DisableWelcomePage=no
DisableDirPage=no
DisableReadyPage=no
DisableFinishedPage=no
VersionInfoCompany={#MyAppPublisher}
VersionInfoDescription={#MyAppName} 安装程序
VersionInfoVersion={#MyAppVersion}

[Languages]
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "在桌面创建快捷方式"; Flags: unchecked
Name: "startmenu"; Description: "在开始菜单创建快捷方式"

[Files]
Source: "..\dist\TTG-Agent\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "icon\ttg.ico"; DestDir: "{app}"; DestName: "ttg.ico"; Flags: ignoreversion

[Icons]
; 名称恰为 TTG Agent，开始菜单「全部」按 T 索引
Name: "{autoprograms}\TTG Agent"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\ttg.ico"; Tasks: startmenu
Name: "{autodesktop}\TTG Agent"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\ttg.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "立即运行 TTG Agent"; WorkingDir: "{app}"; Flags: postinstall skipifsilent nowait

[Code]
// HWND_BROADCAST 为 Inno 内置常量；其余两个需自行声明
const
  WM_SETTINGCHANGE = $001A;
  SMTO_ABORTIFHUNG = $0002;

function SendMessageTimeout(hWnd: LongInt; Msg: LongInt; wParam: LongInt;
  lParam: String; fuFlags: LongInt; uTimeout: LongInt;
  var lpdwResult: LongInt): LongInt;
external 'SendMessageTimeoutW@user32.dll stdcall';

// 广播环境变更：让新开的 PowerShell / 资源管理器立即识别 ttg
procedure BroadcastEnvChange;
var
  Res: LongInt;
begin
  SendMessageTimeout(HWND_BROADCAST, WM_SETTINGCHANGE, 0, 'Environment',
    SMTO_ABORTIFHUNG, 5000, Res);
end;

// 去掉尾部反斜杠，便于路径比较
function TrimSlash(const S: String): String;
begin
  Result := S;
  while (Length(Result) > 0) and (Result[Length(Result)] = '\') do
    Delete(Result, Length(Result), 1);
end;

// 判断用户 PATH 是否已含 Param（防重复追加，忽略大小写与尾斜杠）
function NeedsAddPath(Param: String): Boolean;
var
  OrigPath, Entry: String;
  P: Integer;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    Exit;
  end;
  Param := TrimSlash(UpperCase(Param));
  Result := True;
  while OrigPath <> '' do
  begin
    P := Pos(';', OrigPath);
    if P > 0 then
    begin
      Entry := Copy(OrigPath, 1, P - 1);
      Delete(OrigPath, 1, P);
    end
    else
    begin
      Entry := OrigPath;
      OrigPath := '';
    end;
    if TrimSlash(UpperCase(Entry)) = Param then
    begin
      Result := False;
      Exit;
    end;
  end;
end;

// 幂等追加 {app} 到用户 PATH（已含则跳过）
procedure AddAppToPath(const Dir: String);
var
  Path: String;
begin
  if not NeedsAddPath(Dir) then
    Exit;
  if RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', Path) and (Path <> '') then
    Path := Path + ';' + Dir
  else
    Path := Dir;
  RegWriteExpandStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', Path);
end;

// 从用户 PATH 干净移除 {app}（仅删本应用条目，其余原样保留）
procedure RemoveAppFromPath(const Dir: String);
var
  Path, NewPath, Entry, Target: String;
  P: Integer;
  Changed: Boolean;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', Path) then
    Exit;
  Target := TrimSlash(UpperCase(Dir));
  NewPath := '';
  Changed := False;
  while Path <> '' do
  begin
    P := Pos(';', Path);
    if P > 0 then
    begin
      Entry := Copy(Path, 1, P - 1);
      Delete(Path, 1, P);
    end
    else
    begin
      Entry := Path;
      Path := '';
    end;
    if TrimSlash(UpperCase(Entry)) = Target then
      Changed := True
    else
    begin
      if NewPath <> '' then
        NewPath := NewPath + ';';
      NewPath := NewPath + Entry;
    end;
  end;
  if Changed then
  begin
    if NewPath = '' then
      RegDeleteValue(HKEY_CURRENT_USER, 'Environment', 'Path')
    else
      RegWriteExpandStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', NewPath);
  end;
end;

// 安装后：确保 PATH 已含 {app} 并广播
procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    AddAppToPath(ExpandConstant('{app}'));
    BroadcastEnvChange;
  end;
end;

// 卸载时：从 PATH 移除 {app} 并广播
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
  begin
    RemoveAppFromPath(ExpandConstant('{app}'));
    BroadcastEnvChange;
  end;
end;
