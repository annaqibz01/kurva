; NSIS installer script for kurva (Windows x86_64)
Unicode True
!include "MUI2.nsh"
!include "WinMessages.nsh"
!include "LogicLib.nsh"

!ifndef VERSION
  !define VERSION "2.7.0"
!endif
!ifndef OUTFILE
  !define OUTFILE "kurva-setup.exe"
!endif
!ifndef STAGING_DIR
  !define STAGING_DIR "staging"
!endif

Name "kurva ${VERSION}"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\kurva"
InstallDirRegKey HKCU "Software\kurva" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma

!define MUI_ABORTWARNING
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "${STAGING_DIR}\LICENSE-AGPL-3.0"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Section "kurva CLI" SecMain
  SetOutPath "$INSTDIR"
  File "${STAGING_DIR}\kurva.exe"
  File "${STAGING_DIR}\README.md"
  File "${STAGING_DIR}\NOTICE"
  File "${STAGING_DIR}\LICENSE-AGPL-3.0"
  File "${STAGING_DIR}\LICENSE-COMMERCIAL"

  WriteRegStr HKCU "Software\kurva" "InstallDir" "$INSTDIR"
  WriteUninstaller "$INSTDIR\Uninstall.exe"

  ; Register in Add/Remove Programs (per-user)
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\kurva" "DisplayName" "kurva ${VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\kurva" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\kurva" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\kurva" "Publisher" "annaqibz01"
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\kurva" "NoModify" 1
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\kurva" "NoRepair" 1

  ; Prepend $INSTDIR to user PATH if not already present (takes precedence over older binaries)
  ReadRegStr $0 HKCU "Environment" "Path"
  ${If} $0 == ""
    WriteRegExpandStr HKCU "Environment" "Path" "$INSTDIR"
  ${Else}
    Push ";$0;"
    Push ";$INSTDIR;"
    Call StrStr
    Pop $1
    ${If} $1 == ""
      WriteRegExpandStr HKCU "Environment" "Path" "$INSTDIR;$0"
    ${EndIf}
  ${EndIf}

  SendMessage ${HWND_BROADCAST} ${WM_SETTINGCHANGE} 0 "STR:Environment" /TIMEOUT=5000
SectionEnd

Section "Uninstall"
  Delete "$INSTDIR\kurva.exe"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\NOTICE"
  Delete "$INSTDIR\LICENSE-AGPL-3.0"
  Delete "$INSTDIR\LICENSE-COMMERCIAL"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"

  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\kurva"
  DeleteRegKey HKCU "Software\kurva"

  ; Remove $INSTDIR from user PATH
  ReadRegStr $0 HKCU "Environment" "Path"
  ${If} $0 != ""
    Push "$0"
    Push "$INSTDIR;"
    Call un.StrRep
    Pop $0
    Push "$0"
    Push ";$INSTDIR"
    Call un.StrRep
    Pop $0
    Push "$0"
    Push "$INSTDIR"
    Call un.StrRep
    Pop $0
    WriteRegExpandStr HKCU "Environment" "Path" "$0"
    SendMessage ${HWND_BROADCAST} ${WM_SETTINGCHANGE} 0 "STR:Environment" /TIMEOUT=5000
  ${EndIf}
SectionEnd

; Helper: StrStr (case-insensitive substring search)
Function StrStr
  Exch $R1 ; needle
  Exch
  Exch $R2 ; haystack
  Push $R3
  Push $R4
  Push $R5
  StrLen $R3 $R1
  StrCpy $R4 0
  loop:
    StrCpy $R5 $R2 $R3 $R4
    StrCmp $R5 $R1 done
    StrCmp $R5 "" notfound
    IntOp $R4 $R4 + 1
    Goto loop
  notfound:
    StrCpy $R1 ""
    Goto exit
  done:
    StrCpy $R1 $R2 "" $R4
  exit:
    Pop $R5
    Pop $R4
    Pop $R3
    Pop $R2
    Exch $R1
FunctionEnd

; Helper: un.StrRep (replace all occurrences)
Function un.StrRep
  Exch $R1 ; needle
  Exch
  Exch $R2 ; haystack
  Push $R3
  Push $R4
  Push $R5
  Push $R6
  StrLen $R3 $R1
  StrCpy $R4 ""
  StrCpy $R5 0
  loop:
    StrCpy $R6 $R2 $R3 $R5
    StrCmp $R6 "" done
    StrCmp $R6 $R1 found
    StrCpy $R6 $R2 1 $R5
    StrCpy $R4 "$R4$R6"
    IntOp $R5 $R5 + 1
    Goto loop
  found:
    IntOp $R5 $R5 + $R3
    Goto loop
  done:
    Pop $R6
    Pop $R5
    Pop $R4
    Pop $R3
    Pop $R2
    Exch $R1
    Pop $R1
    Push $R4
FunctionEnd
