from enum import Enum
from typing import List, Tuple, Dict, Optional
import random


class Presence(Enum):
    F = "False"      # False
    T = "True"       # True
    P = "Probable"   # Probable
    U = "Unknown"    # Unknown


class Direction(Enum):
    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"


class DangerType(Enum):
    PIT = "PIT"
    WUMPUS = "WUMPUS"


class Action:
    GO_FORWARD = 1
    TURN_RIGHT = 2
    TURN_LEFT = 3
    GRAB = 4
    SHOOT = 5
    NO_OP = 6


class Location:
    def __init__(self, row: int, col: int):
        self.pit_status = Presence.U
        self.wumpus_status = Presence.U
        self.gold_status = Presence.U
        self.row_index = row
        self.col_index = col
        self.utility_value = 50


class AgentModel:
    def __init__(self):
        self.position = [3, 0]
        self.orientation = Direction.RIGHT
        self.has_arrow = True


class AgentFunction:
    def __init__(self):
        self.agent_name = "Agent Smith"
        
        # Percept variables
        self.bump_detected = False
        self.glitter_detected = False
        self.breeze_detected = False
        self.stench_detected = False
        self.scream_heard = False
        
        # World model
        self.grid_size = 4
        self.world_model = [[Location(i, j) for j in range(self.grid_size)] 
                           for i in range(self.grid_size)]
        self.agent_state = AgentModel()
        
        # Movement and turn mappings
        self.movement_vectors = {
            Direction.UP: (-1, 0),
            Direction.DOWN: (1, 0),
            Direction.LEFT: (0, -1),
            Direction.RIGHT: (0, 1)
        }
        
        self.possible_directions = [Direction.UP, Direction.LEFT, Direction.RIGHT, Direction.DOWN]
        
        # [0]: Left, [1]: Right
        self.turn_options = {
            Direction.UP: (Direction.LEFT, Direction.RIGHT),
            Direction.DOWN: (Direction.RIGHT, Direction.LEFT),
            Direction.LEFT: (Direction.DOWN, Direction.UP),
            Direction.RIGHT: (Direction.UP, Direction.DOWN)
        }
        
        self.confirmed_pit_count = 0
        self.move_count = 0
        self.random_generator = random.Random()

    def process(self, percepts) -> int:
        """Main processing function that takes percepts and returns next action"""
        # Read in the current percepts
        self.bump_detected = percepts.get_bump()
        self.glitter_detected = percepts.get_glitter()
        self.breeze_detected = percepts.get_breeze()
        self.stench_detected = percepts.get_stench()
        self.scream_heard = percepts.get_scream()
        self.move_count += 1
        
        self.update_world_state()
        next_action = self.determine_next_action()
        self.execute_action(next_action)
        
        return next_action

    def update_world_state(self):
        """Update world model based on current percepts"""
        current_row, current_col = self.agent_state.position
        
        self.world_model[current_row][current_col].utility_value -= 1
        self.world_model[current_row][current_col].pit_status = Presence.F
        self.world_model[current_row][current_col].wumpus_status = Presence.F
        
        if self.glitter_detected:
            self.world_model[current_row][current_col].gold_status = Presence.T
        else:
            self.world_model[current_row][current_col].gold_status = Presence.F
        
        if not self.breeze_detected:
            self.update_adjacent_locations(DangerType.PIT, Presence.F)
        else:
            self.update_adjacent_locations(DangerType.PIT, Presence.P)
        
        if not self.stench_detected:
            self.update_adjacent_locations(DangerType.WUMPUS, Presence.F)
        else:
            self.update_adjacent_locations(DangerType.WUMPUS, Presence.P)
        
        if self.scream_heard:
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    self.world_model[i][j].wumpus_status = Presence.F

    def determine_next_action(self) -> int:
        """Determine the next action based on current world state"""
        current_row, current_col = self.agent_state.position
        
        if self.world_model[current_row][current_col].gold_status == Presence.T:
            return Action.GRAB
        
        neighbor_categories = self.categorize_neighbors()
        safe_locations = neighbor_categories[0]
        dangerous_locations = neighbor_categories[1]
        unknown_locations = neighbor_categories[2]
        wumpus_locations = neighbor_categories[3]
        pit_locations = neighbor_categories[4]
        
        total_neighbor_count = len(safe_locations) + len(dangerous_locations) + len(unknown_locations)
        
        # Surrounded by unsafe locations
        if len(dangerous_locations) == total_neighbor_count:
            if self.agent_state.has_arrow and not self.breeze_detected:
                return Action.SHOOT
            else:
                return Action.NO_OP
        
        # Wumpus in one or more locations and agent has arrow
        if len(wumpus_locations) == 1 and self.agent_state.has_arrow:
            return self.get_action_for_location(wumpus_locations[0], Action.SHOOT)
        elif len(dangerous_locations) >= 1 and self.agent_state.has_arrow and self.stench_detected:
            for location in dangerous_locations:
                if location.pit_status != Presence.T:
                    return self.get_action_for_location(location, Action.SHOOT)
        
        # Only one location is safe
        if len(safe_locations) == 1:
            return self.get_action_for_location(safe_locations[0], Action.GO_FORWARD)
        
        # More than one safe locations to move towards
        if len(safe_locations) > 1:
            for location in safe_locations:
                if self.is_gold_possibly_in_direction(location.row_index, location.col_index) == Presence.U:
                    return self.get_action_for_location(location, Action.GO_FORWARD)
            
            # None of the direction have gold
            # Move in direction which does not have a pit
            first_safe_location = safe_locations[0]
            for location in safe_locations:
                if location.utility_value == 50:
                    return self.get_action_for_location(location, Action.GO_FORWARD)
            
            return self.get_action_for_location(first_safe_location, Action.GO_FORWARD)
        
        return Action.NO_OP

    def execute_action(self, next_action: int):
        """Execute the action and update agent state"""
        if next_action == Action.GO_FORWARD:
            self.update_agent_position()
        elif next_action == Action.TURN_LEFT:
            self.agent_state.orientation = self.turn_options[self.agent_state.orientation][0]
        elif next_action == Action.TURN_RIGHT:
            self.agent_state.orientation = self.turn_options[self.agent_state.orientation][1]
        elif next_action == Action.SHOOT:
            self.agent_state.has_arrow = False
            direction_vector = self.movement_vectors[self.agent_state.orientation]
            step_vector = list(direction_vector)
            
            while self.is_valid_location(step_vector):
                row = self.agent_state.position[0] + step_vector[0]
                col = self.agent_state.position[1] + step_vector[1]
                self.world_model[row][col].wumpus_status = Presence.F
                step_vector[0] += direction_vector[0]
                step_vector[1] += direction_vector[1]

    def is_danger_in_direction(self, row: int, col: int) -> bool:
        """Check if there's danger ahead in the direction"""
        offset = [row - self.agent_state.position[0], 
                 col - self.agent_state.position[1]]
        direction_vector = offset.copy()
        
        while self.is_valid_location(offset):
            location = self.world_model[row][col]
            if (location.pit_status in [Presence.P, Presence.T] or 
                location.wumpus_status in [Presence.P, Presence.T]):
                return True
            
            offset[0] += direction_vector[0]
            offset[1] += direction_vector[1]
            row = self.agent_state.position[0] + offset[0]
            col = self.agent_state.position[1] + offset[1]
        
        return False

    def is_gold_possibly_in_direction(self, row: int, col: int) -> Presence:
        """Check if gold might be in the direction"""
        direction_vector = [row - self.agent_state.position[0],
                           col - self.agent_state.position[1]]
        offset = direction_vector.copy()
        
        while self.is_valid_location(offset):
            location = self.world_model[row][col]
            if location.gold_status == Presence.U:
                if location.pit_status in [Presence.P, Presence.T]:
                    return Presence.F
                return Presence.U
            
            offset[0] += direction_vector[0]
            offset[1] += direction_vector[1]
            row = self.agent_state.position[0] + offset[0]
            col = self.agent_state.position[1] + offset[1]
        
        return Presence.F

    def get_action_for_location(self, target_location: Location, action_to_perform: int) -> int:
        """Get the action needed to face target location and perform action"""
        row_diff = target_location.row_index - self.agent_state.position[0]
        col_diff = target_location.col_index - self.agent_state.position[1]
        
        for direction in self.possible_directions:
            direction_vector = self.movement_vectors[direction]
            if row_diff == direction_vector[0] and col_diff == direction_vector[1]:
                if direction == self.agent_state.orientation:
                    return action_to_perform
                else:
                    return self.get_turn_action(self.agent_state.orientation, direction)
        
        return Action.NO_OP

    def get_turn_action(self, current_direction: Direction, target_direction: Direction) -> int:
        """Get turn action to face target direction"""
        if current_direction in [Direction.UP, Direction.DOWN]:
            current_vector = self.movement_vectors[current_direction]
            target_vector = self.movement_vectors[target_direction]
            
            if current_vector[0] == target_vector[1]:
                return Action.TURN_LEFT
            elif current_vector[0] == -target_vector[0]:
                return Action.TURN_LEFT
            elif current_vector[0] == -target_vector[1]:
                return Action.TURN_RIGHT
        
        elif current_direction in [Direction.LEFT, Direction.RIGHT]:
            current_vector = self.movement_vectors[current_direction]
            target_vector = self.movement_vectors[target_direction]
            
            if current_vector[1] == target_vector[0]:
                return Action.TURN_RIGHT
            elif current_vector[1] == -target_vector[1]:
                return Action.TURN_LEFT
            elif current_vector[1] == -target_vector[0]:
                return Action.TURN_LEFT
        
        return Action.NO_OP

    def update_adjacent_locations(self, danger_type: DangerType, presence_status: Presence):
        """Update adjacent locations based on percepts"""
        probable_locations = []
        confirmed_locations = []
        
        for direction in self.possible_directions:
            direction_vector = self.movement_vectors[direction]
            if self.is_valid_location(direction_vector):
                result_status = self.update_location_danger_status(
                    direction_vector, danger_type, presence_status)
                
                if result_status in [Presence.U, Presence.P]:
                    probable_locations.append(direction_vector)
                if result_status == Presence.T:
                    confirmed_locations.append(direction_vector)
        
        if len(probable_locations) == 1:
            offset = probable_locations[0]
            row = self.agent_state.position[0] + offset[0]
            col = self.agent_state.position[1] + offset[1]
            
            if danger_type == DangerType.WUMPUS:
                self.world_model[row][col].wumpus_status = Presence.T
                self.mark_all_other_locations_as_safe(DangerType.WUMPUS)
            elif danger_type == DangerType.PIT:
                if len(confirmed_locations) == 0:
                    self.world_model[row][col].pit_status = Presence.T
                    self.confirmed_pit_count += 1
                    
                    if self.confirmed_pit_count == 2:
                        self.mark_all_other_locations_as_safe(DangerType.PIT)

    def update_location_danger_status(self, direction_vector: Tuple[int, int], 
                                     danger_type: DangerType, 
                                     presence_status: Presence) -> Presence:
        """Update danger status for a specific location"""
        row = self.agent_state.position[0] + direction_vector[0]
        col = self.agent_state.position[1] + direction_vector[1]
        
        if danger_type == DangerType.PIT:
            if self.world_model[row][col].pit_status in [Presence.U, Presence.P]:
                self.world_model[row][col].pit_status = presence_status
            return self.world_model[row][col].pit_status
        elif danger_type == DangerType.WUMPUS:
            if self.world_model[row][col].wumpus_status in [Presence.U, Presence.P]:
                self.world_model[row][col].wumpus_status = presence_status
            return self.world_model[row][col].wumpus_status
        
        return Presence.U

    def mark_all_other_locations_as_safe(self, danger_type: DangerType):
        """Mark all other locations as safe when all dangers are found"""
        if danger_type == DangerType.PIT:
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    if self.world_model[i][j].pit_status != Presence.T:
                        self.world_model[i][j].pit_status = Presence.F
        elif danger_type == DangerType.WUMPUS:
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    if self.world_model[i][j].wumpus_status != Presence.T:
                        self.world_model[i][j].wumpus_status = Presence.F

    def categorize_neighbors(self) -> List[List[Location]]:
        """Categorize neighboring locations by safety status"""
        safe_locations = []
        dangerous_locations = []
        unknown_locations = []
        wumpus_locations = []
        pit_locations = []
        
        direction_priority = [self.agent_state.orientation] + [
            d for d in self.possible_directions if d != self.agent_state.orientation
        ]
        
        for direction in direction_priority:
            direction_vector = self.movement_vectors[direction]
            if self.is_valid_location(direction_vector):
                row = self.agent_state.position[0] + direction_vector[0]
                col = self.agent_state.position[1] + direction_vector[1]
                neighbor = self.world_model[row][col]
                
                if neighbor.pit_status == Presence.F and neighbor.wumpus_status == Presence.F:
                    safe_locations.append(neighbor)
                elif (neighbor.pit_status in [Presence.P, Presence.T] or 
                      neighbor.wumpus_status in [Presence.P, Presence.T]):
                    dangerous_locations.append(neighbor)
                    if neighbor.wumpus_status == Presence.T:
                        wumpus_locations.append(neighbor)
                    elif neighbor.pit_status == Presence.T:
                        pit_locations.append(neighbor)
                else:
                    unknown_locations.append(neighbor)
        
        return [safe_locations, dangerous_locations, unknown_locations, 
                wumpus_locations, pit_locations]

    def is_valid_location(self, direction_vector: Tuple[int, int]) -> bool:
        """Check if location is within grid bounds"""
        row = self.agent_state.position[0] + direction_vector[0]
        col = self.agent_state.position[1] + direction_vector[1]
        
        return 0 <= row < self.grid_size and 0 <= col < self.grid_size

    def update_agent_position(self):
        """Update agent position based on current orientation"""
        direction_vector = self.movement_vectors[self.agent_state.orientation]
        if self.is_valid_location(direction_vector):
            self.agent_state.position[0] += direction_vector[0]
            self.agent_state.position[1] += direction_vector[1]

    def get_agent_name(self) -> str:
        """Return the agent's name"""
        return self.agent_name
