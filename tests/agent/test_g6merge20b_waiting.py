"""Waiting summaries preserve ordinary names and unrelated numbers."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from topdown_agent.agent import continuation


def _history(request, *arguments):
    calls = [{'name': 'run_workflow', 'args': args, 'id': f'call-{index}'}
             for index, args in enumerate(arguments)]
    return [HumanMessage(content=request, id='request'), AIMessage(content='', tool_calls=calls)]


@pytest.mark.parametrize('lang', ['zh', 'en'])
def test_waiting_keeps_ordinary_tool_and_step_words(lang):
    history = _history('请用 TopFD 和 TopPIC 处理 data/a.raw，误差 10 ppm。',
                       {'step_id': 'topfd'}, {'step_id': 'search'})
    first = 'TopFD 已完成；Search 仍在等待'
    second = 'Should the search step use 10 ppm?'
    assert continuation._waiting_summary_text(first, history, lang) == first
    assert continuation._waiting_summary_text(second, history, lang) == second


def test_waiting_hides_prefixed_ids_but_keeps_request_words():
    history = _history('Use TopFD for this task.', {'step_id': 'topfd'}, {'step_id': 'search'},
                       {'step_id': 'step-internal-654'})
    text = continuation._waiting_summary_text(
        'TopFD finished; step search waits; step-internal-654 is active.', history, 'en')
    assert 'TopFD' in text
    assert 'step search' not in text and 'step-internal-654' not in text


def test_waiting_hides_keyed_pid_but_preserves_the_same_ordinary_number():
    history = _history('Summarize the result.', {'pid': 4821})
    text = continuation._waiting_summary_text('total: 4821 (pid 4821)', history, 'en')
    assert 'total: 4821' in text
    assert 'pid 4821' not in text
    assert text.count('4821') == 1


def test_request_word_is_preserved_even_if_it_is_also_a_node_identifier():
    history = _history('Use searcher to process the input.', {'node_id': 'searcher'})
    text = 'searcher 已完成；后续步骤仍在等待'
    assert continuation._waiting_summary_text(text, history, 'zh') == text
