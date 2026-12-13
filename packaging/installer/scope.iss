; Instalador do Scope (Inno Setup 6.5+). Gere antes o executável:
;   .venv\Scripts\python -m PyInstaller packaging\scope_scanbody.spec --noconfirm --distpath build\dist --workpath build\work
; Depois:  ISCC packaging\installer\scope.iss   ->  build\installer\Scope-Setup-<versão>.exe

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#define AppName "Scope"
#define AppExe "Scope Scanbody.exe"
#define Src "..\..\build\dist\Scope Scanbody"

[Setup]
AppId={{6B1E8C2A-3F4D-4B7E-9A51-5C0D2E7F8A13}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Rodrigo Pereira Cobo
AppPublisherURL=https://github.com/RodrigoCobo
AppSupportURL=https://github.com/RodrigoCobo/scope-dental-tools
VersionInfoVersion={#AppVersion}
VersionInfoDescription={#AppName} Dental Tools
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
DisableDirPage=auto
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\..\build\installer
OutputBaseFilename=Scope-Setup-{#AppVersion}
SetupIconFile=..\scope.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
WizardStyle=modern dark
WizardSizePercent=110
WizardImageFile=wizard_side.bmp
WizardSmallImageFile=wizard_small.bmp
WizardImageStretch=yes
Compression=lzma2/max
SolidCompression=yes
LZMANumBlockThreads=2
CloseApplications=yes
RestartApplications=no
ShowLanguageDialog=auto
UsePreviousLanguage=no

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "ptbr"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
Name: "pt"; MessagesFile: "compiler:Languages\Portuguese.isl"
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"
Name: "de"; MessagesFile: "compiler:Languages\German.isl"
Name: "it"; MessagesFile: "compiler:Languages\Italian.isl"
Name: "ru"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "uk"; MessagesFile: "compiler:Languages\Ukrainian.isl"
Name: "ja"; MessagesFile: "compiler:Languages\Japanese.isl"
Name: "ko"; MessagesFile: "compiler:Languages\Korean.isl"

[Files]
Source: "{#Src}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; AppUserModelID: "Scope.Scanbody"

[Run]
; tela final: abrir o programa (marcado)
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
; atualização automática (instalação silenciosa): reabre sozinho
Filename: "{app}\{#AppExe}"; Flags: nowait; Check: WizardSilent

[UninstallDelete]
Type: files; Name: "{autodesktop}\{#AppName}.lnk"

[Code]
var
  DesktopBox: TNewCheckBox;

{ tela final: opção de criar o atalho na área de trabalho, acima de "Abrir o Scope" }
procedure InitializeWizard;
begin
  DesktopBox := TNewCheckBox.Create(WizardForm);
  DesktopBox.Parent := WizardForm.FinishedPage;
  DesktopBox.Caption := CustomMessage('CreateDesktopIcon');
  DesktopBox.Checked := True;
  DesktopBox.Left := WizardForm.RunList.Left;
  DesktopBox.Width := WizardForm.RunList.Width;
  DesktopBox.Height := ScaleY(20);
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if CurPageID = wpFinished then
  begin
    DesktopBox.Top := WizardForm.RunList.Top;
    WizardForm.RunList.Top := DesktopBox.Top + DesktopBox.Height + ScaleY(6);
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  { ssDone vem depois da tela final: é quando o usuário já escolheu }
  if (CurStep = ssDone) and (not WizardSilent) and DesktopBox.Checked then
    CreateShellLink(ExpandConstant('{autodesktop}\{#AppName}.lnk'), '{#AppName}',
      ExpandConstant('{app}\{#AppExe}'), '', ExpandConstant('{app}'), ExpandConstant('{app}\{#AppExe}'), 0, SW_SHOWNORMAL);
end;
