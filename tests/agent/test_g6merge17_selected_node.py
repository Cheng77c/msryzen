from topdown_agent.agent import continuation


def test_similar_user_text_is_unchanged():
    text = "[context: user selected node notes] Please retain this."
    assert continuation.request_text(text) == text
