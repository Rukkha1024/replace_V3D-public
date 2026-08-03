Attribute VB_Name = "ReportGenerator"
Option Explicit

' ==================================================================================
' Module: ReportGenerator
' Purpose: Meta 및 filter_pass 기반 통합 리포트
'          - report_meta_inform: 전체 피험자 대상 (Platform 변수 포함)
'          - report_meta_inform_mixed: young/old filter_pass subject 대상
' ==================================================================================

Public Function RunIntegratedAnalysisSilent() As Boolean
    RunIntegratedAnalysisCore True
    RunIntegratedAnalysisSilent = True
End Function

Private Sub RunIntegratedAnalysisCore(ByVal silent As Boolean)
    Dim t As Double
    t = Timer

    DeleteSheet "meta_dist_combined"
    DeleteSheet "platform_mixed_dist_combined"

    GenerateReport_Meta
    GenerateReport_Mixed

    If Not silent Then
        MsgBox "모든 통합 분석 리포트 생성이 완료되었습니다." & vbCrLf & _
               "- report_meta_inform (전체 + Platform 변수)" & vbCrLf & _
               "- report_meta_inform_mixed (young/old filter_pass subject 필터)" & vbCrLf & vbCrLf & _
               "소요 시간: " & Format(Timer - t, "0.00") & "초", vbInformation, "완료"
    End If
End Sub

Public Sub GenerateReport_Meta()
    Dim wsSrc As Worksheet, wsOut As Worksheet
    Dim dMeta As Variant
    Dim nCols As Long, c As Long, rowOut As Long
    Dim subjName As String

    Dim arrTotal As Object, arrYoung As Object, arrOld As Object
    Dim dictGenderTotal As Object, dictGenderYoung As Object, dictGenderOld As Object
    Dim dictAllSummary As Object

    Set arrTotal = CreateObject("Scripting.Dictionary")
    Set arrYoung = CreateObject("Scripting.Dictionary")
    Set arrOld = CreateObject("Scripting.Dictionary")
    Set dictGenderTotal = CreateObject("Scripting.Dictionary")
    Set dictGenderYoung = CreateObject("Scripting.Dictionary")
    Set dictGenderOld = CreateObject("Scripting.Dictionary")
    Set dictAllSummary = GetMetaReportPlatformSummary()

    On Error Resume Next
    Set wsSrc = ThisWorkbook.Worksheets("meta")
    On Error GoTo 0
    If wsSrc Is Nothing Then MsgBox "'meta' 시트가 없습니다.", vbCritical: Exit Sub

    dMeta = wsSrc.Range("A1").CurrentRegion.Value
    nCols = UBound(dMeta, 2)

    Dim rAge As Long, rGender As Long, rHeight As Long, rWeight As Long
    Dim rBack As Long, rForw As Long, rTUGs As Long, rTUGf As Long
    Dim rSit As Long, rFlex As Long
    Dim rSLS() As Long, rGrip() As Long

    rAge = FindItemRow(dMeta, "나이")
    rGender = FindItemRow(dMeta, "성별")
    rHeight = FindItemRow(dMeta, "키")
    rWeight = FindItemRow(dMeta, "몸무게")
    rBack = FindItemRow(dMeta, "backward_dir(cm)")
    rForw = FindItemRow(dMeta, "forward_dir(cm)")
    rTUGs = FindItemRow(dMeta, "TUG_slow(s)")
    rTUGf = FindItemRow(dMeta, "TUG_fast(s)")
    rSit = FindItemRow(dMeta, "sit_to_stand_squat")
    rFlex = FindItemRow(dMeta, "체전굴")
    rSLS = GetRowIndices(dMeta, Array("SLS_R_1(s)", "SLS_R_2(s)", "SLS_L_1(s)", "SLS_L_2(s)"))
    rGrip = GetRowIndices(dMeta, Array("grip_R_1(kg)", "grip_R_2(kg)", "grip_L_1(kg)", "grip_L_2(kg)"))

    Dim ageVal As Variant, isOld As Boolean, gStd As String
    Dim hasAge As Boolean
    Dim summary As Object

    For c = 2 To nCols
        subjName = CStr(dMeta(1, c))

        ageVal = GetValue(dMeta, rAge, c)
        hasAge = Not IsNA(ageVal)
        isOld = False

        If hasAge Then
            If CDbl(ageVal) >= 60 Then isOld = True
            AddData arrTotal, "나이", ageVal
            If isOld Then AddData arrOld, "나이", ageVal Else AddData arrYoung, "나이", ageVal
        End If

        If rGender > 0 Then
            gStd = StandardizeGender(dMeta(rGender, c))
            If gStd <> "" Then
                dictGenderTotal(gStd) = dictGenderTotal(gStd) + 1
                If hasAge Then
                    If isOld Then
                        dictGenderOld(gStd) = dictGenderOld(gStd) + 1
                    Else
                        dictGenderYoung(gStd) = dictGenderYoung(gStd) + 1
                    End If
                End If
            End If
        End If

        Set summary = Nothing
        If dictAllSummary.Exists(subjName) Then
            Set summary = dictAllSummary(subjName)
        End If

        If Not summary Is Nothing Then
            ProcessDirectVal summary("Trials"), "Mixed", hasAge, isOld, arrTotal, arrYoung, arrOld
            ProcessDirectVal summary("Step"), "Step", hasAge, isOld, arrTotal, arrYoung, arrOld
            ProcessDirectVal summary("Nonstep"), "Nonstep", hasAge, isOld, arrTotal, arrYoung, arrOld
            ProcessDirectVal summary("Velocity"), "Mixed Velocities", hasAge, isOld, arrTotal, arrYoung, arrOld
        End If

        ProcessVar dMeta, c, rHeight, "키", hasAge, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, c, rWeight, "몸무게", hasAge, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, c, rBack, "backward_dir(cm)", hasAge, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, c, rForw, "forward_dir(cm)", hasAge, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, c, rTUGs, "TUG_slow(s)", hasAge, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, c, rTUGf, "TUG_fast(s)", hasAge, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, c, rSit, "sit_to_stand_squat", hasAge, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, c, rFlex, "체전굴", hasAge, isOld, arrTotal, arrYoung, arrOld
        ProcessBestVar dMeta, c, rSLS, "SLS_best", hasAge, isOld, arrTotal, arrYoung, arrOld
        ProcessBestVar dMeta, c, rGrip, "grip_best", hasAge, isOld, arrTotal, arrYoung, arrOld
    Next c

    Set wsOut = GetOrAddSheet("report_meta_inform", wsSrc)
    wsOut.Cells.Clear
    wsOut.Cells.Font.Name = "맑은 고딕"
    wsOut.Cells.Font.Size = 10
    rowOut = 1

    rowOut = WriteDemographicsTable(wsOut, rowOut, dictGenderTotal, dictGenderYoung, dictGenderOld, _
                                    GetN(arrTotal, "나이"), GetN(arrYoung, "나이"), GetN(arrOld, "나이"))

    rowOut = rowOut + 3

    Dim varKeys As Variant, varHeaders As Variant
    varKeys = Array("나이", "키", "몸무게", "Mixed", "Step", "Nonstep", "Mixed Velocities", _
                    "backward_dir(cm)", "forward_dir(cm)", "TUG_slow(s)", "TUG_fast(s)", _
                    "SLS_best", "grip_best", "sit_to_stand_squat", "체전굴")

    varHeaders = Array("나이", "키", "몸무게", "Trials", "Step_trials", "Nonstep_trials", "Velocities", _
                       "backward_dir(cm)", "forward_dir(cm)", "TUG_slow(s)", "TUG_fast(s)", _
                       "SLS_best", "grip_best", "sit_to_stand_squat", "체전굴")

    WriteSideBySideStats wsOut, rowOut, varKeys, varHeaders, arrTotal, arrOld, arrYoung

    wsOut.Columns("A:T").AutoFit
    wsOut.Activate
    wsOut.Range("A1").Select
End Sub

Public Sub GenerateReport_Mixed()
    Dim wsMeta As Worksheet, wsOut As Worksheet
    Dim dMeta As Variant
    Dim rowOut As Long
    Dim subjName As String

    Dim arrTotal As Object, arrYoung As Object, arrOld As Object
    Dim dictGenderTotal As Object, dictGenderYoung As Object, dictGenderOld As Object
    Dim dictYoungSubjects As Object, dictOldSubjects As Object, dictReportSubjects As Object
    Dim dictYoungSummary As Object, dictOldSummary As Object

    Set arrTotal = CreateObject("Scripting.Dictionary")
    Set arrYoung = CreateObject("Scripting.Dictionary")
    Set arrOld = CreateObject("Scripting.Dictionary")
    Set dictGenderTotal = CreateObject("Scripting.Dictionary")
    Set dictGenderYoung = CreateObject("Scripting.Dictionary")
    Set dictGenderOld = CreateObject("Scripting.Dictionary")

    On Error Resume Next
    Set wsMeta = ThisWorkbook.Worksheets("meta")
    On Error GoTo 0
    If wsMeta Is Nothing Then
        MsgBox "필수 시트 누락", vbCritical
        Exit Sub
    End If

    dMeta = wsMeta.Range("A1").CurrentRegion.Value

    Set dictYoungSubjects = GetFilterPassSubjectSet("young")
    Set dictOldSubjects = GetFilterPassSubjectSet("old")
    Set dictReportSubjects = MergeSubjectSets(dictYoungSubjects, dictOldSubjects)
    Set dictYoungSummary = GetFilterPassPlatformSummary("young")
    Set dictOldSummary = GetFilterPassPlatformSummary("old")

    Set wsOut = GetOrAddSheet("report_meta_inform_mixed", wsMeta)
    wsOut.Cells.Clear
    wsOut.Cells.Font.Name = "맑은 고딕"
    wsOut.Cells.Font.Size = 10

    If dictReportSubjects.Count = 0 Then
        wsOut.Range("A1").Value = "filter_pass 대상 subject가 없습니다."
        wsOut.Activate
        wsOut.Range("A1").Select
        Exit Sub
    End If

    Dim rAge As Long, rGender As Long, rHeight As Long, rWeight As Long
    Dim rBack As Long, rForw As Long, rTUGs As Long, rTUGf As Long
    Dim rSit As Long, rFlex As Long
    Dim rSLS() As Long, rGrip() As Long

    rAge = FindItemRow(dMeta, "나이")
    rGender = FindItemRow(dMeta, "성별")
    rHeight = FindItemRow(dMeta, "키")
    rWeight = FindItemRow(dMeta, "몸무게")
    rBack = FindItemRow(dMeta, "backward_dir(cm)")
    rForw = FindItemRow(dMeta, "forward_dir(cm)")
    rTUGs = FindItemRow(dMeta, "TUG_slow(s)")
    rTUGf = FindItemRow(dMeta, "TUG_fast(s)")
    rSit = FindItemRow(dMeta, "sit_to_stand_squat")
    rFlex = FindItemRow(dMeta, "체전굴")
    rSLS = GetRowIndices(dMeta, Array("SLS_R_1(s)", "SLS_R_2(s)", "SLS_L_1(s)", "SLS_L_2(s)"))
    rGrip = GetRowIndices(dMeta, Array("grip_R_1(kg)", "grip_R_2(kg)", "grip_L_1(kg)", "grip_L_2(kg)"))

    Dim matchedCol As Long, ageVal As Variant
    Dim gStd As String
    Dim hasAge As Boolean, isOld As Boolean
    Dim filterSubj As Variant
    Dim summary As Object

    For Each filterSubj In dictReportSubjects.Keys
        subjName = CStr(filterSubj)
        matchedCol = FindSubjectColumn(dMeta, subjName)
        If matchedCol = 0 Then GoTo NextSubject

        hasAge = False
        ageVal = GetValue(dMeta, rAge, matchedCol)
        If Not IsNA(ageVal) Then
            hasAge = True
            AddData arrTotal, "나이", ageVal
        End If

        isOld = dictOldSubjects.Exists(subjName)
        If hasAge Then
            If isOld Then
                AddData arrOld, "나이", ageVal
            ElseIf dictYoungSubjects.Exists(subjName) Then
                AddData arrYoung, "나이", ageVal
            End If
        End If

        If rGender > 0 Then
            gStd = StandardizeGender(dMeta(rGender, matchedCol))
            If gStd <> "" Then
                dictGenderTotal(gStd) = dictGenderTotal(gStd) + 1
                If isOld Then
                    dictGenderOld(gStd) = dictGenderOld(gStd) + 1
                ElseIf dictYoungSubjects.Exists(subjName) Then
                    dictGenderYoung(gStd) = dictGenderYoung(gStd) + 1
                End If
            End If
        End If

        Set summary = Nothing
        If isOld Then
            If dictOldSummary.Exists(subjName) Then Set summary = dictOldSummary(subjName)
        ElseIf dictYoungSummary.Exists(subjName) Then
            Set summary = dictYoungSummary(subjName)
        End If

        If Not summary Is Nothing Then
            ProcessDirectVal summary("Trials"), "Mixed", True, isOld, arrTotal, arrYoung, arrOld
            ProcessDirectVal summary("Step"), "Step", True, isOld, arrTotal, arrYoung, arrOld
            ProcessDirectVal summary("Nonstep"), "Nonstep", True, isOld, arrTotal, arrYoung, arrOld
            ProcessDirectVal summary("Velocity"), "Mixed Velocities", True, isOld, arrTotal, arrYoung, arrOld
        End If

        ProcessVar dMeta, matchedCol, rHeight, "키", True, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, matchedCol, rWeight, "몸무게", True, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, matchedCol, rBack, "backward_dir(cm)", True, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, matchedCol, rForw, "forward_dir(cm)", True, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, matchedCol, rTUGs, "TUG_slow(s)", True, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, matchedCol, rTUGf, "TUG_fast(s)", True, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, matchedCol, rSit, "sit_to_stand_squat", True, isOld, arrTotal, arrYoung, arrOld
        ProcessVar dMeta, matchedCol, rFlex, "체전굴", True, isOld, arrTotal, arrYoung, arrOld
        ProcessBestVar dMeta, matchedCol, rSLS, "SLS_best", True, isOld, arrTotal, arrYoung, arrOld
        ProcessBestVar dMeta, matchedCol, rGrip, "grip_best", True, isOld, arrTotal, arrYoung, arrOld
NextSubject:
    Next filterSubj

    rowOut = 1
    rowOut = WriteDemographicsTable(wsOut, rowOut, dictGenderTotal, dictGenderYoung, dictGenderOld, _
                                    GetN(arrTotal, "나이"), GetN(arrYoung, "나이"), GetN(arrOld, "나이"))

    rowOut = rowOut + 3

    Dim varKeys As Variant, varHeaders As Variant
    varKeys = Array("나이", "키", "몸무게", "Mixed", "Step", "Nonstep", "Mixed Velocities", _
                    "backward_dir(cm)", "forward_dir(cm)", "TUG_slow(s)", "TUG_fast(s)", _
                    "SLS_best", "grip_best", "sit_to_stand_squat", "체전굴")

    varHeaders = Array("나이", "키", "몸무게", "Trials", "Step_trials", "Nonstep_trials", "Velocities", _
                       "backward_dir(cm)", "forward_dir(cm)", "TUG_slow(s)", "TUG_fast(s)", _
                       "SLS_best", "grip_best", "sit_to_stand_squat", "체전굴")

    WriteSideBySideStats wsOut, rowOut, varKeys, varHeaders, arrTotal, arrOld, arrYoung

    wsOut.Columns("A:T").AutoFit
    wsOut.Activate
    wsOut.Range("A1").Select
End Sub

Private Function WriteDemographicsTable(ws As Worksheet, r As Long, _
                                        dictG_Total As Object, dictG_Young As Object, dictG_Old As Object, _
                                        nTotal As Long, nYoung As Long, nOld As Long) As Long
    ws.Cells(r, 1).Value = "그룹"
    ws.Cells(r, 2).Value = "N"
    ws.Cells(r, 3).Value = "Male"
    ws.Cells(r, 4).Value = "Female"

    With ws.Range(ws.Cells(r, 1), ws.Cells(r, 4))
        .Font.Bold = True
        .Borders(xlEdgeBottom).LineStyle = xlContinuous
        .HorizontalAlignment = xlCenter
    End With
    r = r + 1

    WriteDemoRow ws, r, "전체", nTotal, dictG_Total
    r = r + 1
    WriteDemoRow ws, r, "젊은 성인", nYoung, dictG_Young
    r = r + 1
    WriteDemoRow ws, r, "노인", nOld, dictG_Old

    WriteDemographicsTable = r
End Function

Private Sub WriteDemoRow(ws As Worksheet, r As Long, title As String, n As Long, dict As Object)
    Dim cntM As Long, cntF As Long
    If dict.Exists("Male") Then cntM = dict("Male") Else cntM = 0
    If dict.Exists("Female") Then cntF = dict("Female") Else cntF = 0

    ws.Cells(r, 1).Value = title
    ws.Cells(r, 2).Value = n

    If n > 0 Then
        ws.Cells(r, 3).Value = cntM & " (" & Format(cntM / n, "0%") & ")"
        ws.Cells(r, 4).Value = cntF & " (" & Format(cntF / n, "0%") & ")"
    Else
        ws.Cells(r, 3).Value = "0 (0%)"
        ws.Cells(r, 4).Value = "0 (0%)"
    End If
    ws.Cells(r, 1).HorizontalAlignment = xlCenter
    ws.Cells(r, 2).HorizontalAlignment = xlCenter
End Sub

Private Sub WriteSideBySideStats(ws As Worksheet, startRow As Long, _
                                 keys As Variant, headers As Variant, _
                                 dictTotal As Object, dictOld As Object, dictYoung As Object)

    Dim r As Long
    r = startRow

    ws.Cells(r, 1).Value = "전체"
    ws.Range(ws.Cells(r, 1), ws.Cells(r, 6)).Merge

    ws.Cells(r, 8).Value = "노인"
    ws.Range(ws.Cells(r, 8), ws.Cells(r, 13)).Merge

    ws.Cells(r, 15).Value = "젊은 성인"
    ws.Range(ws.Cells(r, 15), ws.Cells(r, 20)).Merge

    ws.Rows(r).Font.Bold = True
    ws.Rows(r).HorizontalAlignment = xlCenter
    r = r + 1

    Dim cols As Variant, i As Long, cStart As Long
    cols = Array(1, 8, 15)

    For i = LBound(cols) To UBound(cols)
        cStart = cols(i)
        ws.Cells(r, cStart).Value = "변수"
        ws.Cells(r, cStart + 1).Value = "평균"
        ws.Cells(r, cStart + 2).Value = "표준편차"
        ws.Cells(r, cStart + 3).Value = "최소"
        ws.Cells(r, cStart + 4).Value = "최대"
        ws.Cells(r, cStart + 5).Value = "N"

        With ws.Range(ws.Cells(r, cStart), ws.Cells(r, cStart + 5))
            .Borders(xlEdgeBottom).LineStyle = xlContinuous
            .Font.Bold = True
            .HorizontalAlignment = xlCenter
        End With
    Next i
    r = r + 1

    Dim k As Long, key As String, headerName As String
    For k = LBound(keys) To UBound(keys)
        key = CStr(keys(k))
        headerName = CStr(headers(k))

        WriteStatBlock ws, r, 1, headerName, dictTotal, key
        WriteStatBlock ws, r, 8, headerName, dictOld, key
        WriteStatBlock ws, r, 15, headerName, dictYoung, key
        r = r + 1
    Next k
End Sub

Private Sub WriteStatBlock(ws As Worksheet, r As Long, c As Long, _
                           name As String, dict As Object, key As String)
    ws.Cells(r, c).Value = name

    If dict.Exists(key) Then
        Dim coll As Collection
        Set coll = dict(key)
        Dim n As Long
        n = coll.Count

        If n > 0 Then
            Dim vals() As Double, i As Long
            ReDim vals(1 To n)
            For i = 1 To n
                vals(i) = coll(i)
            Next i

            Dim avg As Double, sd As Double, mn As Double, mx As Double
            avg = WorksheetFunction.Average(vals)
            If n > 1 Then sd = WorksheetFunction.StDev_S(vals) Else sd = 0
            mn = WorksheetFunction.Min(vals)
            mx = WorksheetFunction.Max(vals)

            ws.Cells(r, c + 1).Value = avg
            ws.Cells(r, c + 2).Value = sd
            ws.Cells(r, c + 3).Value = mn
            ws.Cells(r, c + 4).Value = mx
            ws.Cells(r, c + 5).Value = n
            ws.Range(ws.Cells(r, c + 1), ws.Cells(r, c + 4)).NumberFormat = "0.00"
        Else
            ws.Cells(r, c + 5).Value = 0
        End If
    Else
        ws.Cells(r, c + 5).Value = 0
    End If
End Sub

Private Function GetN(dict As Object, key As String) As Long
    If dict.Exists(key) Then GetN = dict(key).Count Else GetN = 0
End Function

Private Function StandardizeGender(val As Variant) As String
    If IsNA(val) Then StandardizeGender = "": Exit Function
    Dim s As String
    s = Trim(UCase(CStr(val)))
    If s = "M" Or s = "MALE" Or s = "남" Or s = "남자" Or s = "MAN" Then
        StandardizeGender = "Male"
    ElseIf s = "F" Or s = "FEMALE" Or s = "여" Or s = "여자" Or s = "WOMAN" Then
        StandardizeGender = "Female"
    Else
        StandardizeGender = s
    End If
End Function

Private Sub ProcessVar(data As Variant, colIdx As Long, rowIdx As Long, key As String, _
                       hasAge As Boolean, isOld As Boolean, _
                       dictTotal As Object, dictYoung As Object, dictOld As Object)
    If rowIdx <= 0 Then Exit Sub
    Dim v As Variant
    v = data(rowIdx, colIdx)
    If IsNA(v) Or Not IsNumeric(v) Then Exit Sub
    AddData dictTotal, key, v
    If hasAge Then
        If isOld Then AddData dictOld, key, v Else AddData dictYoung, key, v
    End If
End Sub

Private Sub ProcessDirectVal(valIn As Variant, key As String, _
                             hasAge As Boolean, isOld As Boolean, _
                             dictTotal As Object, dictYoung As Object, dictOld As Object)
    If IsNA(valIn) Or Not IsNumeric(valIn) Then Exit Sub
    AddData dictTotal, key, valIn
    If hasAge Then
        If isOld Then AddData dictOld, key, valIn Else AddData dictYoung, key, valIn
    End If
End Sub

Private Sub ProcessBestVar(data As Variant, colIdx As Long, rowIndices As Variant, key As String, _
                           hasAge As Boolean, isOld As Boolean, _
                           dictTotal As Object, dictYoung As Object, dictOld As Object)
    Dim bestVal As Variant
    bestVal = GetBestValueFromRows(data, colIdx, rowIndices)
    If Not IsEmpty(bestVal) Then
        AddData dictTotal, key, bestVal
        If hasAge Then
            If isOld Then AddData dictOld, key, bestVal Else AddData dictYoung, key, bestVal
        End If
    End If
End Sub

Private Sub AddData(dict As Object, key As String, val As Variant)
    If Not dict.Exists(key) Then Set dict(key) = New Collection
    dict(key).Add CDbl(val)
End Sub

Private Function GetBestValueFromRows(data As Variant, colIdx As Long, rowIndices As Variant) As Variant
    Dim i As Long, rIdx As Long
    Dim maxVal As Double, hasVal As Boolean
    Dim v As Variant
    hasVal = False
    For i = LBound(rowIndices) To UBound(rowIndices)
        rIdx = rowIndices(i)
        If rIdx > 0 Then
            v = data(rIdx, colIdx)
            If Not IsNA(v) And IsNumeric(v) Then
                If Not hasVal Or CDbl(v) > maxVal Then
                    maxVal = CDbl(v)
                    hasVal = True
                End If
            End If
        End If
    Next i
    If hasVal Then GetBestValueFromRows = maxVal Else GetBestValueFromRows = Empty
End Function

Private Function GetRowIndices(data As Variant, names As Variant) As Long()
    Dim res() As Long
    Dim i As Long
    ReDim res(LBound(names) To UBound(names))
    For i = LBound(names) To UBound(names)
        res(i) = FindItemRow(data, CStr(names(i)))
    Next i
    GetRowIndices = res
End Function

Private Function GetValue(data As Variant, r As Long, c As Long) As Variant
    If r > 0 Then GetValue = data(r, c) Else GetValue = Empty
End Function

Private Function IsNA(v As Variant) As Boolean
    If IsEmpty(v) Then IsNA = True: Exit Function
    If IsError(v) Then IsNA = True: Exit Function
    If VarType(v) = vbString Then
        Dim s As String
        s = Trim(UCase(v))
        If s = "" Or s = "NA" Or s = "N/A" Or s = "-" Or Left(s, 1) = "#" Then IsNA = True: Exit Function
    End If
    If IsNumeric(v) And v = 0 Then IsNA = False
End Function

Private Function FindItemRow(data As Variant, name As String) As Long
    Dim r As Long
    For r = 1 To UBound(data, 1)
        If CStr(data(r, 1)) = name Then FindItemRow = r: Exit Function
    Next r
    FindItemRow = 0
End Function

Private Function FindSubjectColumn(data As Variant, subjectName As String) As Long
    Dim c As Long
    For c = 2 To UBound(data, 2)
        If CStr(data(1, c)) = subjectName Then
            FindSubjectColumn = c
            Exit Function
        End If
    Next c
    FindSubjectColumn = 0
End Function

Private Function MergeSubjectSets(dictYoung As Object, dictOld As Object) As Object
    Dim merged As Object
    Set merged = CreateObject("Scripting.Dictionary")

    Dim key As Variant
    For Each key In dictYoung.Keys
        merged(CStr(key)) = True
    Next key

    For Each key In dictOld.Keys
        merged(CStr(key)) = True
    Next key

    Set MergeSubjectSets = merged
End Function

Private Function GetOrAddSheet(sheetName As String, afterSheet As Worksheet) As Worksheet
    On Error Resume Next
    Set GetOrAddSheet = ThisWorkbook.Worksheets(sheetName)
    On Error GoTo 0
    If GetOrAddSheet Is Nothing Then
        Set GetOrAddSheet = ThisWorkbook.Worksheets.Add(After:=afterSheet)
        GetOrAddSheet.Name = sheetName
    End If
End Function

Private Sub DeleteSheet(sheetName As String)
    On Error Resume Next
    Application.DisplayAlerts = False
    ThisWorkbook.Worksheets(sheetName).Delete
    Application.DisplayAlerts = True
    On Error GoTo 0
End Sub
