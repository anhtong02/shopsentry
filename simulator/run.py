import logging
import random
import argparse
import time
import yaml
from pathlib import Path
from typing import List, Dict, Any

from simulator.producer import EventProducer
from simulator.agents.normal_user import NormalUser
from simulator.agents.bot_agent import BotAgent
from simulator.agents.fraud_ring import FraudRing
from simulator.agents.churning_user import ChurningUser
from simulator.event_schema import BaseEvent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_scenario(scenario_name: str) -> Dict[str, Any]:
    """Loads the requested scenario from the YAML config."""
    config_path = Path(__file__).parent / "scenarios.yaml"

    with open(config_path, 'r') as file:
        scenarios: Dict[str, Any] = yaml.safe_load(file)

    if scenario_name not in scenarios:
        raise ValueError(f"❌ Scenario '{scenario_name}' not found in scenarios.yaml")

    # We wrap it in dict() to guarantee to Mypy that it's returning a dictionary
    return dict(scenarios[scenario_name])


def generate_events(config: Dict[str, Any]) -> List[BaseEvent]:
    """Spawns agents based on the scenario counts and returns all their events,
    sorted by timestamp so different users' clicks are interleaved."""
    all_events: List[BaseEvent] = []

    for _ in range(config.get('normal_users', 0)):
        all_events.extend(NormalUser().generate_session())

    for _ in range(config.get('bots', 0)):
        all_events.extend(BotAgent().generate_session())

    for _ in range(config.get('fraud_rings', 0)):
        ring = FraudRing(size=random.randint(5, 8))
        all_events.extend(ring.generate_all_events())

    for _ in range(config.get('churning_users', 0)):
        all_events.extend(ChurningUser().generate_lifecycle())

    all_events.sort(key=lambda x: x.timestamp)
    return all_events


def send_events(producer: EventProducer, events: List[BaseEvent]) -> None:
    for i, event in enumerate(events):
        producer.send_event(event)
        if i % 10000 == 0:
            producer.poll()
            logger.info(f"Sent {i} events...")
    producer.flush()


def run_simulation(scenario_name: str) -> None:
    """Batch mode: generate one scenario, send it, exit."""
    producer = EventProducer()

    logger.info(f"📜 Loading scenario: {scenario_name.upper()}")
    config = load_scenario(scenario_name)

    logger.info("🎨 Generating agent populations based on config...")
    events = generate_events(config)
    logger.info(f"📊 Total events generated: {len(events)}")

    logger.info("🚀 Pumping stream to Redpanda...")
    send_events(producer, events)
    logger.info("✅ Simulation complete! Check your Redpanda console.")


def run_continuous(scenario_name: str, interval: float) -> None:
    """Continuous mode: the always-on marketplace.

    Every `interval` seconds, spawn a fresh wave of shoppers from the scenario
    and send their events. scenarios.yaml is re-read every wave, so editing the
    scenario's numbers changes the traffic mix live, without a restart.
    """
    producer = EventProducer()
    logger.info(f"🏪 Marketplace open: scenario '{scenario_name}', a new wave every {interval:.0f}s")
    wave = 0
    try:
        while True:
            started = time.monotonic()
            wave += 1
            try:
                config = load_scenario(scenario_name)
            except Exception as e:  # e.g. a typo while editing the YAML
                logger.error(f"Couldn't read scenario, retrying next wave: {e}")
            else:
                events = generate_events(config)
                send_events(producer, events)
                mix = ", ".join(f"{k}={v}" for k, v in config.items())
                logger.info(f"🌊 Wave {wave}: {len(events)} events sent ({mix})")
            time.sleep(max(0.0, interval - (time.monotonic() - started)))
    except KeyboardInterrupt:
        logger.info("🛑 Marketplace closing, flushing remaining events...")
        producer.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ShopSentry Traffic Simulator")
    parser.add_argument(
        "--scenario",
        type=str,
        default="normal_day",
        help="Which traffic scenario to run (e.g., normal_day, bot_attack, mixed, live)"
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Run forever, sending a new wave of shoppers every --interval seconds"
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=30,
        help="Seconds between waves in continuous mode"
    )

    args = parser.parse_args()
    if args.continuous:
        run_continuous(args.scenario, args.interval)
    else:
        run_simulation(args.scenario)