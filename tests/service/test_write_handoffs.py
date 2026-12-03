"""Independent descriptor write handoffs using ordinary local files."""
import json
import os
import sqlite3
from pathlib import Path
import pytest
from tests.service.test_transition_streaming import source_table
from topdown_agent.service import library_conversion as conversion

@pytest.mark.xfail(strict=True, raises=AssertionError, reason="DEC-337: progress replacement can replace an ordinary file moved into this private state directory")
@pytest.mark.parametrize('when', ['initial', 'update'])
def test_progress_replacement_keeps_new_existing_file(tmp_path, monkeypatch, when):
    source=source_table(tmp_path); output=tmp_path/'converted.tsv'
    content=b'existing unrelated content'
    donor=tmp_path/'unrelated.txt'; donor.write_bytes(content)
    real=os.replace; observed={}; count=0
    def replacing(src,dst,*args,**kwargs):
        nonlocal count
        if str(dst)=='progress.json':
            count+=1
            if count==(1 if when=='initial' else 2):
                fd=kwargs['dst_dir_fd']
                real(str(donor),dst,dst_dir_fd=fd)
                observed['injected']=True
        return real(src,dst,*args,**kwargs)
    monkeypatch.setattr(os,'replace',replacing)
    error=None
    try: conversion.convert_library(source,output)
    except (OSError,ValueError,sqlite3.Error) as exc: error=str(exc)
    target=conversion.state_dir(output)/'progress.json'
    actual=target.read_bytes() if target.exists() else None
    details={'when':when,'actual':actual.decode() if actual else actual,'error':error,'output_exists':output.exists()}
    print(json.dumps(details))
    assert observed.get('injected')
    assert actual==content,details
