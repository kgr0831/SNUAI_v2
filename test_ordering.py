from src.ordering import order_to_position

def test_order_to_position():
    order = [4, 2, 1, 3]
    expected_answer = [3, 2, 4, 1]
    answer = order_to_position(order)
    assert answer == expected_answer, f"Failed: expected {expected_answer}, got {answer}"
    print("test_order_to_position passed!")

if __name__ == "__main__":
    test_order_to_position()
