from pramaan.patram import build_messages


def test_single_question_lists_one_image_placeholder_per_image():
    messages = build_messages("What is this?", n_images=2)
    assert messages == [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "What is this?"}],
    }]


def test_history_puts_images_only_in_first_turn():
    messages = build_messages("And the tariff?", n_images=1, history=[("Who is it?", "Mr. A. Kumar")])
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[0]["content"][0] == {"type": "image"}
    assert messages[1]["content"] == "Mr. A. Kumar"
    assert messages[2]["content"] == [{"type": "text", "text": "And the tariff?"}]


def test_no_images():
    assert build_messages("Hi", n_images=0)[0]["content"] == [{"type": "text", "text": "Hi"}]
