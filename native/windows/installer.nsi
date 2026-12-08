Unicode true
!include "MUI2.nsh"

!ifndef VERSION
  !define VERSION "2.0.0"
!endif
!ifndef SOURCE_DIR
  !error "SOURCE_DIR is required"
!endif
!ifndef LAUNCHER
  !error "LAUNCHER is required"
!endif
!ifndef OUTPUT_DIR
  !define OUTPUT_DIR "."
!endif

Name "banot ${VERSION}"
OutFile "${OUTPUT_DIR}\banot-${VERSION}-Windows-x64-Setup.exe"
InstallDir "$LOCALAPPDATA\Programs\banot"
InstallDirRegKey HKCU "Software\banot" "InstallDir"
RequestExecutionLevel user

!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\start.cmd"
!define MUI_FINISHPAGE_RUN_TEXT "启动 banot"
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"

Section "banot" SecMain
  SetOutPath "$INSTDIR"
  File /oname=banot.exe "${LAUNCHER}"
  File "${SOURCE_DIR}\native\windows\start.cmd"
  File "${SOURCE_DIR}\native\windows\stop.cmd"
  File "${SOURCE_DIR}\native\windows\status.cmd"
  File "${SOURCE_DIR}\native\windows\replace-keys.cmd"
  SetOutPath "$INSTDIR\payload"
  File /r "${SOURCE_DIR}\*"
  SetOutPath "$INSTDIR"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  WriteRegStr HKCU "Software\banot" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\banot" "DisplayName" "banot"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\banot" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\banot" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  CreateDirectory "$SMPROGRAMS\banot"
  CreateShortcut "$SMPROGRAMS\banot\启动 banot.lnk" "$INSTDIR\start.cmd" "" "$INSTDIR\banot.exe"
  CreateShortcut "$SMPROGRAMS\banot\停止 banot.lnk" "$INSTDIR\stop.cmd" "" "$INSTDIR\banot.exe"
  CreateShortcut "$SMPROGRAMS\banot\查看状态.lnk" "$INSTDIR\status.cmd" "" "$INSTDIR\banot.exe"
  CreateShortcut "$SMPROGRAMS\banot\更新 OKX API.lnk" "$INSTDIR\replace-keys.cmd" "" "$INSTDIR\banot.exe"
  CreateShortcut "$DESKTOP\banot.lnk" "$INSTDIR\start.cmd" "" "$INSTDIR\banot.exe"
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\banot.lnk"
  RMDir /r "$SMPROGRAMS\banot"
  RMDir /r "$INSTDIR"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\banot"
  DeleteRegKey HKCU "Software\banot"
  MessageBox MB_OK "程序已卸载。为防止误删密钥和日志，$LOCALAPPDATA\banot 中的本机数据已保留。"
SectionEnd
