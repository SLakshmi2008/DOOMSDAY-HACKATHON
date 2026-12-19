
import time
import json
import uuid

from storage import (
    initialize_database,
    save_message,
    get_queued_messages,
    update_message_status,
    get_all_messages
)

from mesh import MeshNetwork


def create_message(source, destination, text, priority="NORMAL"):
    priority_ranks = {
        "CRITICAL": 0,
        "HIGH": 1,
        "NORMAL": 2
    }

    return {
        "id": "msg_" + str(uuid.uuid4())[:8],
        "src": source,
        "dst": destination,
        "text": text,
        "priority": priority,
        "priority_rank": priority_ranks[priority],
        "status": "QUEUED",
        "path_json": None,
        "retries": 0,
        "created_at": time.time(),
        "ack_at": None
    }


def transmit_message(message, network):
    max_retries = 3

    for attempt in range(max_retries):
        print("\nTransmission attempt:", attempt + 1)

        route = network.find_route(
            message["src"],
            message["dst"]
        )

        if route is None:
            print("No route available. Message remains queued.")

            update_message_status(
                message["id"],
                "QUEUED",
                retries=attempt
            )
            return False

        path = json.dumps(route)
        print("Route found:", " -> ".join(route))

        update_message_status(
            message["id"],
            "IN_TRANSIT",
            path_json=path,
            retries=attempt
        )

        if network.transmission_succeeds(route):
            print("Message delivered successfully!")

            update_message_status(
                message["id"],
                "DELIVERED",
                ack_at=time.time(),
                path_json=path,
                retries=attempt
            )
            return True

        print("Packet lost! Retrying...")

    print("Maximum retries reached. Message remains queued.")

    update_message_status(
        message["id"],
        "QUEUED",
        retries=max_retries
    )
    return False


def flush_queue(network):
    queued_messages = get_queued_messages()

    if not queued_messages:
        print("No queued messages.")
        return

    print("\nFlushing queued messages...")
    print("Queue order:")

    for row in queued_messages:
        print(row[4], "-", row[0])

    for row in queued_messages:
        message = {
            "id": row[0],
            "src": row[1],
            "dst": row[2],
            "text": row[3],
            "priority": row[4],
            "priority_rank": row[5],
            "status": row[6],
            "path_json": row[7],
            "retries": row[8],
            "created_at": row[9],
            "ack_at": row[10]
        }

        transmit_message(message, network)


def restore_node_and_flush(network, node_id):
    network.set_node_status(node_id, True)
    print("\nNode", node_id, "restored!")
    flush_queue(network)


def display_message_report():
    print("\n========== MESSAGE DELIVERY REPORT ==========")

    messages = get_all_messages()

    for msg in messages:
        print("\nMessage ID:", msg[0])
        print("Source:", msg[1])
        print("Destination:", msg[2])
        print("Priority:", msg[3])
        print("Status:", msg[4])
        print("Route:", msg[5])
        print("Retries:", msg[6])
        print("Created at:", msg[7])
        print("ACK time:", msg[8])

    print("\n=============================================")


if __name__ == "__main__":

    initialize_database()
    network = MeshNetwork()

    print("\n--- TEST 1: ALTERNATIVE ROUTING ---")

    network.set_node_status("R-1", False)

    message1 = create_message(
        "E-616", "E-838",
        "Emergency message through alternate route",
        "NORMAL"
    )

    save_message(message1)
    transmit_message(message1, network)

    network.set_node_status("R-1", True)

    print("\n--- TEST 2: DESTINATION OFFLINE ---")

    network.set_node_status("E-838", False)

    normal_message = create_message(
        "E-616", "E-838",
        "Normal status update", "NORMAL"
    )

    critical_message = create_message(
        "E-616", "E-838",
        "Critical emergency alert", "CRITICAL"
    )

    save_message(normal_message)
    save_message(critical_message)

    transmit_message(normal_message, network)
    transmit_message(critical_message, network)

    print("\n--- TEST 3: DESTINATION RESTORED ---")

    restore_node_and_flush(network, "E-838")

    print("\n--- TEST 4: FINAL MESSAGE REPORT ---")

    display_message_report()
