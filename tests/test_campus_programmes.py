from backend.campus.programmes import _table_rows, branch_names


def test_branch_aliases_keep_specializations_distinct():
    assert branch_names("CSE and CSE (AI and ML)") == ("AI/ML", "CSE")
    assert branch_names("mechanical 2-1 and civil") == ("ME", "CE")


def test_split_grid_recovers_codes_credits_and_printed_subtotal():
    header = ["S.No", "BOS", "Group", "Course Code", "Course Name", "L", "T", "P", "Total"]
    rows, total, complete = _table_rows([
        header,
        ["1", "CSE", "PC", "GR22A2071", "Java Programming Lab", "0", "0", "2", "2"],
        ["", "IT", "PC", "GR22A2072", "Database", "0", "0", "1.5", "1.5"],
        ["2", None, None, None, "Management Systems Lab", None, None, None, None],
        ["TOTAL", None, None, None, None, "0", "0", "3.5", "3.5"],
        ["3", "CSE", "MC", "GR22A2109", "Research Project", "0", "0", "2", "2"],
    ])
    assert complete and total == 3.5
    assert [r["name"] for r in rows] == ["Java Programming Lab", "Database Management Systems Lab", "Research Project"]
    assert [r["credits"] for r in rows] == [2, 1.5, 2]
    assert [r["outside_subtotal"] for r in rows] == [False, False, True]
