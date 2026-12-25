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

Name "nabot ${VERSION}"
OutFile "${OUTPUT_DIR}\nabot-${VERSION}-Windows-x64-Setup.exe"
InstallDir "$LOCALAPPDATA\Programs\nabot"
InstallDirRegKey HKCU "Software\nabot" "InstallDir"
RequestExecutionLevel user

!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\start.cmd"
!define MUI_FINISHPAGE_RUN_TEXT "启动 nabot"
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"

Section "nabot" SecMain
  SetOutPath "$INSTDIR"
  File /oname=nabot.exe "${LAUNCHER}"
  File "${SOURCE_DIR}\native\windows\start.cmd"
  File "${SOURCE_DIR}\native\windows\stop.cmd"
  File "${SOURCE_DIR}\native\windows\status.cmd"
  File "${SOURCE_DIR}\native\windows\replace-keys.cmd"
  SetOutPath "$INSTDIR\payload"
  File /r "${SOURCE_DIR}\*"
  SetOutPath "$INSTDIR"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  WriteRegStr HKCU "Software\nabot" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\nabot" "DisplayName" "nabot"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\nabot" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\nabot" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  CreateDirectory "$SMPROGRAMS\nabot"
  CreateShortcut "$SMPROGRAMS\nabot\启动 nabot.lnk" "$INSTDIR\start.cmd" "" "$INSTDIR\nabot.exe"
  CreateShortcut "$SMPROGRAMS\nabot\停止 nabot.lnk" "$INSTDIR\stop.cmd" "" "$INSTDIR\nabot.exe"
  CreateShortcut "$SMPROGRAMS\nabot\查看状态.lnk" "$INSTDIR\status.cmd" "" "$INSTDIR\nabot.exe"
  CreateShortcut "$SMPROGRAMS\nabot\更新 OKX API.lnk" "$INSTDIR\replace-keys.cmd" "" "$INSTDIR\nabot.exe"
  CreateShortcut "$DESKTOP\nabot.lnk" "$INSTDIR\start.cmd" "" "$INSTDIR\nabot.exe"
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\nabot.lnk"
  RMDir /r "$SMPROGRAMS\nabot"
  RMDir /r "$INSTDIR"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\nabot"
  DeleteRegKey HKCU "Software\nabot"
  MessageBox MB_OK "程序已卸载。为防止误删密钥和日志，$LOCALAPPDATA\nabot 中的本机数据已保留。"
SectionEnd
