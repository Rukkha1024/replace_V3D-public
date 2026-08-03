Attribute VB_Name = "modFilterPass"
'================================================================
' modFilterPass - add a filter_pass column to the platform sheet
'
' Implements the _apply_filter logic from 02_apply_post_filter_from_meta.py.
' - UpdateFilterPass records filter_pass for the young group (age < 30).
' - report_meta_inform_mixed computes a separate subject set for the old group
'   (age > 50).
'================================================================
Option Explicit

Private Const YOUNG_AGE_MAX_EXCLUSIVE As Double = 30#
Private Const OLD_AGE_MIN_EXCLUSIVE As Double = 50#

Public Sub UpdateFilterPass()
    UpdateFilterPassCore False
End Sub

Public Function UpdateFilterPassSilent() As Boolean
    UpdateFilterPassCore True
    UpdateFilterPassSilent = True
End Function

Private Sub UpdateFilterPassCore(ByVal silent As Boolean)

    Dim wsPlatform  As Worksheet
    Dim wsMeta      As Worksheet
    Dim trialPass() As Boolean
    Dim dictPaired As Object
    Dim lastRow As Long

    On Error Resume Next
    Set wsPlatform = ThisWorkbook.Sheets("platform")
    Set wsMeta = ThisWorkbook.Sheets("meta")
    On Error GoTo 0

    If wsPlatform Is Nothing Or wsMeta Is Nothing Then
        MsgBox "Could not find the platform or meta sheet.", vbCritical
        Exit Sub
    End If

    Set dictPaired = CreateObject("Scripting.Dictionary")
    If Not ComputeFilterPassState(wsPlatform, wsMeta, "young", trialPass, dictPaired, lastRow) Then Exit Sub

    Dim colFilterPass As Long
    colFilterPass = EnsureFilterPassColumn(wsPlatform)

    Application.ScreenUpdating = False

    wsPlatform.Cells(1, colFilterPass).Value = "filter_pass"

    Dim cntTrue As Long
    Dim i As Long
    Dim subjName As String
    cntTrue = 0

    For i = 2 To lastRow
        subjName = Trim(CStr(wsPlatform.Cells(i, 1).Value))
        If trialPass(i) And dictPaired.Exists(subjName) Then
            wsPlatform.Cells(i, colFilterPass).Value = True
            cntTrue = cntTrue + 1
        Else
            wsPlatform.Cells(i, colFilterPass).Value = False
        End If
    Next i

    Application.ScreenUpdating = True

    If Not silent Then
        MsgBox "filter_pass completed." & vbCrLf & _
               "Rule: young (age < 30)" & vbCrLf & _
               "Column: " & Split(wsPlatform.Cells(1, colFilterPass).Address, "$")(1) & vbCrLf & _
               "TRUE: " & cntTrue & " / Total: " & (lastRow - 1), vbInformation
    End If

End Sub

Public Function GetFilterPassSubjectSet(Optional ByVal ageMode As String = "young") As Object
    Dim wsPlatform As Worksheet
    Dim wsMeta As Worksheet
    Dim trialPass() As Boolean
    Dim dictPaired As Object
    Dim lastRow As Long

    On Error Resume Next
    Set wsPlatform = ThisWorkbook.Sheets("platform")
    Set wsMeta = ThisWorkbook.Sheets("meta")
    On Error GoTo 0

    Set dictPaired = CreateObject("Scripting.Dictionary")

    If wsPlatform Is Nothing Or wsMeta Is Nothing Then
        Set GetFilterPassSubjectSet = dictPaired
        Exit Function
    End If

    Call ComputeFilterPassState(wsPlatform, wsMeta, ageMode, trialPass, dictPaired, lastRow)
    Set GetFilterPassSubjectSet = dictPaired
End Function

Public Function GetFilterPassPlatformSummary(Optional ByVal ageMode As String = "young") As Object
    Dim wsPlatform As Worksheet
    Dim wsMeta As Worksheet
    Dim wsActual As Worksheet
    Dim trialPass() As Boolean
    Dim dictPaired As Object
    Dim lastRow As Long

    On Error Resume Next
    Set wsPlatform = ThisWorkbook.Sheets("platform")
    Set wsMeta = ThisWorkbook.Sheets("meta")
    Set wsActual = ThisWorkbook.Sheets("actual_velocity")
    On Error GoTo 0

    Set dictPaired = CreateObject("Scripting.Dictionary")

    If wsPlatform Is Nothing Or wsMeta Is Nothing Then
        Set GetFilterPassPlatformSummary = CreateObject("Scripting.Dictionary")
        Exit Function
    End If

    If Not ComputeFilterPassState(wsPlatform, wsMeta, ageMode, trialPass, dictPaired, lastRow) Then
        Set GetFilterPassPlatformSummary = CreateObject("Scripting.Dictionary")
        Exit Function
    End If

    Dim dictActualVel As Object
    Set dictActualVel = BuildActualVelocityMap(wsActual)

    Dim dictSummary As Object
    Set dictSummary = CreateObject("Scripting.Dictionary")

    Dim i As Long
    Dim subjName As String
    Dim stepTF As String
    Dim nominalVel As String
    Dim summary As Object

    For i = 2 To lastRow
        If trialPass(i) Then
            subjName = Trim(CStr(wsPlatform.Cells(i, 1).Value))
            If dictPaired.Exists(subjName) Then
                nominalVel = Trim(CStr(wsPlatform.Cells(i, 2).Value))
                stepTF = Trim(CStr(wsPlatform.Cells(i, 5).Value))

                If Not dictSummary.Exists(subjName) Then
                    Set summary = CreateObject("Scripting.Dictionary")
                    summary("Trials") = 0#
                    summary("Step") = 0#
                    summary("Nonstep") = 0#
                    summary("Velocity") = ResolveActualVelocity(dictActualVel, nominalVel)
                    Set dictSummary(subjName) = summary
                End If

                Set summary = dictSummary(subjName)
                summary("Trials") = CDbl(summary("Trials")) + 1#

                If stepTF = "step" Then
                    summary("Step") = CDbl(summary("Step")) + 1#
                ElseIf stepTF = "nonstep" Then
                    summary("Nonstep") = CDbl(summary("Nonstep")) + 1#
                End If

                summary("Velocity") = ResolveActualVelocity(dictActualVel, nominalVel)
            End If
        End If
    Next i

    Set GetFilterPassPlatformSummary = dictSummary
End Function

Public Function GetMetaReportPlatformSummary() As Object
    Dim wsPlatform As Worksheet
    Dim wsActual As Worksheet
    Dim dictPairs As Object
    Dim dictBest As Object
    Dim dictActualVel As Object
    Dim lastRow As Long
    Dim r As Long
    Dim subjName As String
    Dim nominalVel As String
    Dim stepTF As String
    Dim key As String
    Dim pairInfo As Object
    Dim bestInfo As Object

    On Error Resume Next
    Set wsPlatform = ThisWorkbook.Sheets("platform")
    Set wsActual = ThisWorkbook.Sheets("actual_velocity")
    On Error GoTo 0

    Set dictPairs = CreateObject("Scripting.Dictionary")
    Set dictBest = CreateObject("Scripting.Dictionary")
    Set dictActualVel = BuildActualVelocityMap(wsActual)

    If wsPlatform Is Nothing Then
        Set GetMetaReportPlatformSummary = dictBest
        Exit Function
    End If

    lastRow = wsPlatform.Cells(wsPlatform.Rows.Count, 1).End(xlUp).Row

    For r = 2 To lastRow
        subjName = Trim(CStr(wsPlatform.Cells(r, 1).Value))
        nominalVel = Trim(CStr(wsPlatform.Cells(r, 2).Value))
        stepTF = Trim(CStr(wsPlatform.Cells(r, 5).Value))

        If Len(subjName) = 0 Or Len(nominalVel) = 0 Then GoTo NextRow

        key = subjName & "|" & nominalVel
        If Not dictPairs.Exists(key) Then
            Set pairInfo = CreateObject("Scripting.Dictionary")
            pairInfo("Subject") = subjName
            pairInfo("NominalVelocity") = nominalVel
            pairInfo("NumericVelocity") = ResolveActualVelocity(dictActualVel, nominalVel)
            pairInfo("Step") = 0#
            pairInfo("Nonstep") = 0#
            Set dictPairs(key) = pairInfo
        End If

        Set pairInfo = dictPairs(key)
        If stepTF = "step" Then
            pairInfo("Step") = CDbl(pairInfo("Step")) + 1#
        ElseIf stepTF = "nonstep" Then
            pairInfo("Nonstep") = CDbl(pairInfo("Nonstep")) + 1#
        End If
NextRow:
    Next r

    Dim pairKey As Variant
    For Each pairKey In dictPairs.Keys
        Set pairInfo = dictPairs(pairKey)
        If CDbl(pairInfo("Step")) >= 1# And CDbl(pairInfo("Nonstep")) >= 1# Then
            subjName = CStr(pairInfo("Subject"))
            If Not dictBest.Exists(subjName) Then
                Set bestInfo = ClonePlatformSummary(pairInfo)
                bestInfo("Trials") = CDbl(bestInfo("Step")) + CDbl(bestInfo("Nonstep"))
                bestInfo("Velocity") = CDbl(bestInfo("NumericVelocity"))
                Set dictBest(subjName) = bestInfo
            Else
                Set bestInfo = dictBest(subjName)
                If CDbl(pairInfo("NumericVelocity")) > CDbl(bestInfo("NumericVelocity")) Then
                    Set bestInfo = ClonePlatformSummary(pairInfo)
                    bestInfo("Trials") = CDbl(bestInfo("Step")) + CDbl(bestInfo("Nonstep"))
                    bestInfo("Velocity") = CDbl(bestInfo("NumericVelocity"))
                    Set dictBest(subjName) = bestInfo
                End If
            End If
        End If
    Next pairKey

    Set GetMetaReportPlatformSummary = dictBest
End Function

Private Function ComputeFilterPassState(ByVal wsPlatform As Worksheet, _
                                        ByVal wsMeta As Worksheet, _
                                        ByVal ageMode As String, _
                                        ByRef trialPass() As Boolean, _
                                        ByRef dictPaired As Object, _
                                        ByRef lastRow As Long) As Boolean

    Dim dictAge         As Object
    Dim dictDominant    As Object
    Set dictAge = CreateObject("Scripting.Dictionary")
    Set dictDominant = CreateObject("Scripting.Dictionary")

    Dim metaLastCol As Long
    metaLastCol = wsMeta.Cells(1, wsMeta.Columns.Count).End(xlToLeft).Column

    Dim j As Long
    Dim subjKey As String
    For j = 2 To metaLastCol
        subjKey = Trim(CStr(wsMeta.Cells(1, j).Value))
        If Len(subjKey) > 0 Then
            dictAge(subjKey) = wsMeta.Cells(3, j).Value
            dictDominant(subjKey) = UCase(Trim(CStr(wsMeta.Cells(7, j).Value)))
        End If
    Next j

    lastRow = wsPlatform.Cells(wsPlatform.Rows.Count, 1).End(xlUp).Row
    If lastRow < 2 Then Exit Function

    Dim dictMixed       As Object
    Dim dictSVStep      As Object
    Dim dictSVNonstep   As Object
    Set dictMixed = CreateObject("Scripting.Dictionary")
    Set dictSVStep = CreateObject("Scripting.Dictionary")
    Set dictSVNonstep = CreateObject("Scripting.Dictionary")

    Dim i           As Long
    Dim svKey       As String

    For i = 2 To lastRow
        svKey = Trim(CStr(wsPlatform.Cells(i, 1).Value)) & "|" & _
                Trim(CStr(wsPlatform.Cells(i, 2).Value))
        Select Case Trim(CStr(wsPlatform.Cells(i, 5).Value))
            Case "step"
                If Not dictSVStep.Exists(svKey) Then dictSVStep(svKey) = 0
                dictSVStep(svKey) = dictSVStep(svKey) + 1
            Case "nonstep"
                If Not dictSVNonstep.Exists(svKey) Then dictSVNonstep(svKey) = 0
                dictSVNonstep(svKey) = dictSVNonstep(svKey) + 1
        End Select
    Next i

    Dim svk As Variant
    For Each svk In dictSVStep.Keys
        If dictSVNonstep.Exists(svk) Then
            If dictSVStep(svk) >= 2 And dictSVNonstep(svk) >= 2 Then
                dictMixed(svk) = True
            End If
        End If
    Next svk

    Dim dictMaxVel As Object
    Set dictMaxVel = CreateObject("Scripting.Dictionary")
    Dim parts() As String
    Dim sv As Variant
    Dim subj As String
    Dim vel As Double

    For Each sv In dictMixed.Keys
        parts = Split(CStr(sv), "|")
        subj = parts(0)
        vel = CDbl(parts(1))
        If Not dictMaxVel.Exists(subj) Then
            dictMaxVel(subj) = vel
        ElseIf vel > dictMaxVel(subj) Then
            dictMaxVel(subj) = vel
        End If
    Next sv

    Dim removeKeys As Object
    Set removeKeys = CreateObject("Scripting.Dictionary")
    For Each sv In dictMixed.Keys
        parts = Split(CStr(sv), "|")
        subj = parts(0)
        vel = CDbl(parts(1))
        If vel <> dictMaxVel(subj) Then
            removeKeys(sv) = True
        End If
    Next sv

    Dim rk As Variant
    For Each rk In removeKeys.Keys
        dictMixed.Remove CStr(rk)
    Next rk

    ReDim trialPass(2 To lastRow)

    Dim subjName    As String
    Dim stepTF      As String
    Dim stateVal    As String
    Dim dominant    As String
    Dim age         As Variant
    Dim cond1       As Boolean
    Dim cond2       As Boolean
    Dim cond3       As Boolean

    For i = 2 To lastRow
        subjName = Trim(CStr(wsPlatform.Cells(i, 1).Value))
        stepTF = Trim(CStr(wsPlatform.Cells(i, 5).Value))
        stateVal = Trim(CStr(wsPlatform.Cells(i, 4).Value))

        svKey = subjName & "|" & Trim(CStr(wsPlatform.Cells(i, 2).Value))
        cond1 = dictMixed.Exists(svKey)

        cond2 = False
        If dictAge.Exists(subjName) Then
            age = dictAge(subjName)
            cond2 = IsFilterAgePass(age, ageMode)
        End If

        cond3 = False
        If stepTF = "nonstep" Then
            cond3 = True
        ElseIf stepTF = "step" Then
            If dictDominant.Exists(subjName) Then
                dominant = dictDominant(subjName)
                If dominant = "R" And stateVal = "step_L" Then
                    cond3 = True
                ElseIf dominant = "L" And stateVal = "step_R" Then
                    cond3 = True
                End If
            End If
        End If

        trialPass(i) = (cond1 And cond2 And cond3)
    Next i

    Dim dictStepCnt     As Object
    Dim dictNonstepCnt  As Object
    Set dictStepCnt = CreateObject("Scripting.Dictionary")
    Set dictNonstepCnt = CreateObject("Scripting.Dictionary")

    For i = 2 To lastRow
        If trialPass(i) Then
            subjName = Trim(CStr(wsPlatform.Cells(i, 1).Value))
            stepTF = Trim(CStr(wsPlatform.Cells(i, 5).Value))

            If stepTF = "step" Then
                If Not dictStepCnt.Exists(subjName) Then dictStepCnt(subjName) = 0
                dictStepCnt(subjName) = dictStepCnt(subjName) + 1
            ElseIf stepTF = "nonstep" Then
                If Not dictNonstepCnt.Exists(subjName) Then dictNonstepCnt(subjName) = 0
                dictNonstepCnt(subjName) = dictNonstepCnt(subjName) + 1
            End If
        End If
    Next i

    Set dictPaired = CreateObject("Scripting.Dictionary")

    Dim k As Variant
    For Each k In dictStepCnt.Keys
        If dictNonstepCnt.Exists(k) Then
            If dictStepCnt(k) >= 2 And dictNonstepCnt(k) >= 2 Then
                dictPaired(k) = True
            End If
        End If
    Next k

    ComputeFilterPassState = True
End Function

Private Function EnsureFilterPassColumn(ByVal wsPlatform As Worksheet) As Long
    Dim colFilterPass As Long
    colFilterPass = 0

    Dim c As Long
    For c = 1 To wsPlatform.Cells(1, wsPlatform.Columns.Count).End(xlToLeft).Column
        If LCase(Trim(CStr(wsPlatform.Cells(1, c).Value))) = "filter_pass" Then
            colFilterPass = c
            Exit For
        End If
    Next c

    If colFilterPass = 0 Then
        colFilterPass = wsPlatform.Cells(1, wsPlatform.Columns.Count).End(xlToLeft).Column + 1
    End If

    EnsureFilterPassColumn = colFilterPass
End Function

Private Function IsFilterAgePass(ByVal age As Variant, ByVal ageMode As String) As Boolean
    If Not IsNumeric(age) Then Exit Function

    Select Case LCase$(Trim$(ageMode))
        Case "young"
            IsFilterAgePass = (CDbl(age) < YOUNG_AGE_MAX_EXCLUSIVE)
        Case "old"
            IsFilterAgePass = (CDbl(age) > OLD_AGE_MIN_EXCLUSIVE)
        Case "all"
            IsFilterAgePass = True
        Case Else
            IsFilterAgePass = False
    End Select
End Function

Private Function BuildActualVelocityMap(ByVal wsActual As Worksheet) As Object
    Dim dict As Object
    Set dict = CreateObject("Scripting.Dictionary")

    If wsActual Is Nothing Then
        Set BuildActualVelocityMap = dict
        Exit Function
    End If

    Dim lastRow As Long
    lastRow = wsActual.Cells(wsActual.Rows.Count, 1).End(xlUp).Row

    Dim r As Long
    Dim nominalKey As String
    For r = 2 To lastRow
        nominalKey = Trim(CStr(wsActual.Cells(r, 1).Value))
        If Len(nominalKey) > 0 And IsNumeric(wsActual.Cells(r, 2).Value) Then
            dict(nominalKey) = CDbl(wsActual.Cells(r, 2).Value)
        End If
    Next r

    Set BuildActualVelocityMap = dict
End Function

Private Function ResolveActualVelocity(ByVal dictActualVel As Object, ByVal nominalVel As String) As Double
    If dictActualVel.Exists(nominalVel) Then
        ResolveActualVelocity = CDbl(dictActualVel(nominalVel))
    ElseIf IsNumeric(nominalVel) Then
        ResolveActualVelocity = CDbl(nominalVel)
    Else
        ResolveActualVelocity = 0#
    End If
End Function

Private Function ClonePlatformSummary(ByVal source As Object) As Object
    Dim cloned As Object
    Set cloned = CreateObject("Scripting.Dictionary")
    cloned("Subject") = source("Subject")
    cloned("NominalVelocity") = source("NominalVelocity")
    cloned("NumericVelocity") = source("NumericVelocity")
    cloned("Step") = source("Step")
    cloned("Nonstep") = source("Nonstep")
    Set ClonePlatformSummary = cloned
End Function
