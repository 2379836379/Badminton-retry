"""Tensor-only single-serve scoring, sampled at each physics step (no rally timeout)."""

import torch

OUTCOMES = ("active", "success", "high_serve", "double_hit", "net", "out", "miss", "own_half", "interference", "timeout")
ACTIVE, SUCCESS, HIGH, DOUBLE, NET, OUT, MISS, OWN_HALF, INTERFERENCE, TIMEOUT = range(len(OUTCOMES))


class ServeState:
    """A continuous contact counts once; separation followed by recontact is a double hit."""

    def __init__(self, count, device):
        self.server = torch.zeros(count, dtype=torch.long, device=device)
        self.enabled = torch.zeros(count, dtype=torch.bool, device=device)
        self.outcome = torch.zeros(count, dtype=torch.long, device=device)
        self.previous = torch.zeros((count, 3), device=device)
        self.contact = torch.zeros((count, 2), dtype=torch.bool, device=device)
        self.hit = torch.zeros(count, dtype=torch.bool, device=device)
        self.crossed = torch.zeros_like(self.hit)
        self.height = torch.full((count,), float("nan"), device=device)
        self.landing = torch.zeros((count, 3), device=device)
        self.landed = torch.zeros_like(self.hit)
        self.hit_event = torch.zeros_like(self.hit)
        self.cross_event = torch.zeros_like(self.hit)
        self.result_event = torch.zeros_like(self.hit)

    def reset(self, ids, server, enabled, position):
        self.server[ids] = server
        self.enabled[ids] = enabled
        self.previous[ids] = position
        self.outcome[ids] = ACTIVE
        self.contact[ids] = False
        self.hit[ids] = False
        self.crossed[ids] = False
        self.height[ids] = float("nan")
        self.landing[ids] = 0
        self.landed[ids] = False
        for event in (self.hit_event, self.cross_event, self.result_event):
            event[ids] = False

    def begin_step(self):
        for event in (self.hit_event, self.cross_event, self.result_event):
            event.zero_()

    def update(self, position, contact, court, *, max_height=1.15, landing_height=0.03):
        live = self.enabled & (self.outcome == ACTIVE)
        before = self.outcome.clone()
        new_contact = contact & ~self.contact
        own = new_contact.gather(1, self.server[:, None]).squeeze(1) & live
        other = new_contact.gather(1, (1 - self.server)[:, None]).squeeze(1) & live
        first = own & ~self.hit
        self.height[first] = position[first, 2]
        high = first & (position[:, 2] > max_height)
        double = own & self.hit
        legal = first & ~high & ~other
        self.hit |= legal
        self.hit_event |= legal
        self.outcome[high] = HIGH
        self.outcome[double] = DOUBLE
        self.outcome[other & (self.outcome == ACTIVE)] = INTERFERENCE

        prev = self.previous
        sign = 1.0 - 2.0 * self.server
        from_x = sign * (prev[:, 0] - court.net_x)
        to_x = sign * (position[:, 0] - court.net_x)
        crosses = (from_x <= 0) & (to_x > 0)
        dx = position[:, 0] - prev[:, 0]
        t = ((court.net_x - prev[:, 0]) / torch.where(dx.abs() > 1e-8, dx, torch.ones_like(dx))).clamp(0, 1)
        at_net = prev + t[:, None] * (position - prev)
        net_height = court.net_center_height + (court.net_edge_height - court.net_center_height) * (
            at_net[:, 1].abs() / court.doubles_half_width
        ).clamp(max=1)
        net = crosses & (at_net[:, 1].abs() <= court.doubles_half_width) & (at_net[:, 2] < net_height)
        width = court.singles_half_width if court.use_singles_bounds else court.doubles_half_width
        out = (position[:, 0].abs() > court.half_length) | (position[:, 1].abs() > width)
        live &= self.outcome == ACTIVE
        self.outcome[live & net] = NET
        self.outcome[live & ~net & out] = OUT
        cleared = live & ~net & ~out & crosses & self.hit & ~self.crossed
        self.crossed |= cleared
        self.cross_event |= cleared

        land = live & (self.outcome == ACTIVE) & (position[:, 2] <= landing_height)
        self.landing[land] = position[land]
        self.landed |= land
        success = land & self.hit & self.crossed & (to_x > 0)
        self.outcome[land & ~self.hit] = MISS
        self.outcome[land & self.hit & ~success] = OWN_HALF
        self.outcome[success] = SUCCESS
        # Include contact faults as well as flight/landing results.
        self.result_event |= self.enabled & (before == ACTIVE) & (self.outcome != ACTIVE)
        self.contact.copy_(contact)
        self.previous.copy_(position)
