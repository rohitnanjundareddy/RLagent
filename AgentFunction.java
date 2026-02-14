/*
 * Class that defines the agent function.
 *
 * Written by James P. Biagioni (jbiagi1@uic.edu)
 * for CS511 Artificial Intelligence II
 * at The University of Illinois at Chicago
 *
 * Last modified 2/19/07
 *
 * DISCLAIMER:
 * Elements of this application were borrowed from
 * the client-server implementation of the Wumpus
 * World Simulator written by Kruti Mehta at
 * The University of Texas at Arlington.
 *
 */

import javax.naming.PartialResultException;
import java.lang.reflect.Array;
import java.util.*;

// Used for representation of the world model
class Location {
	public Presence pitStatus;
	public Presence wumpusStatus;
	public Presence goldStatus;
	public int rowIndex;
	public int colIndex;
	public int utilityValue;

	public Location(int row, int col) {
		pitStatus = Presence.U;
		wumpusStatus = Presence.U;
		goldStatus = Presence.U;
		rowIndex = row;
		colIndex = col;
		utilityValue = 50;
	}
}

enum Presence {
	F,  // False
	T,  // True
	P,  // Probable
	U   // Unknown
}

enum Direction {
	UP,
	DOWN,
	LEFT,
	RIGHT
}

enum DangerType {
	PIT,
	WUMPUS
}

// Used for representation of the agent
class AgentModel {
	public int[] position;
	public Direction orientation;
	public boolean hasArrow;

	public AgentModel() {
		position = new int[]{3, 0};
		orientation = Direction.RIGHT;
		hasArrow = true;
	}
}

@SuppressWarnings("unchecked")
class AgentFunction {

	// string to store the agent's name
	// do not remove this variable
	private String agentName = "Agent Smith";

	// all of these variables are created and used
	// for illustration purposes; you may delete them
	// when implementing your own intelligent agent
	private int[] actionTable;
	private boolean bumpDetected;
	private boolean glitterDetected;
	private boolean breezeDetected;
	private boolean stenchDetected;
	private boolean screamHeard;
	private Random randomGenerator;
	private Location[][] worldModel = new Location[4][4];
	private AgentModel agentState = new AgentModel();
	private int gridSize = 4;
	private HashMap<Direction, int[]> movementVectors = new HashMap<Direction, int[]>();
	private Direction[] possibleDirections = new Direction[]{Direction.UP, Direction.LEFT, Direction.RIGHT, Direction.DOWN};
	private HashMap<Direction, Direction[]> turnOptions = new HashMap<Direction, Direction[]>(); // [0]: Left, [1]: Right
	private int confirmedPitCount = 0;
	private int moveCount = 0;

	public AgentFunction() {
		// for illustration purposes; you may delete all code
		// inside this constructor when implementing your
		// own intelligent agent

		// this integer array will store the agent actions

		initializeWorldModel();

		actionTable = new int[8];

		actionTable[0] = Action.GO_FORWARD;
		actionTable[1] = Action.GO_FORWARD;
		actionTable[2] = Action.GO_FORWARD;
		actionTable[3] = Action.GO_FORWARD;
		actionTable[4] = Action.TURN_RIGHT;
		actionTable[5] = Action.TURN_LEFT;
		actionTable[6] = Action.GRAB;
		actionTable[7] = Action.SHOOT;

		//printModel();
		// new random number generator, for
		// randomly picking actions to execute
		randomGenerator = new Random();
	}

	public int process(TransferPercept percepts) {
		// To build your own intelligent agent, replace
		// all code below this comment block. You have
		// access to all percepts through the object
		// 'tp' as illustrated here:

		// read in the current percepts
		bumpDetected = percepts.getBump();
		glitterDetected = percepts.getGlitter();
		breezeDetected = percepts.getBreeze();
		stenchDetected = percepts.getStench();
		screamHeard = percepts.getScream();
		moveCount += 1;
		int nextAction = Action.GO_FORWARD;

		updateWorldState();
		nextAction = determineNextAction();
		executeAction(nextAction);

		// return action to be performed
		return nextAction;
	}

	// Based on the incoming percepts update the current world Model
	public void updateWorldState() {
		int currentRow = agentState.position[0];
		int currentCol = agentState.position[1];

		worldModel[currentRow][currentCol].utilityValue -= 1;

		worldModel[currentRow][currentCol].pitStatus = Presence.F;
		worldModel[currentRow][currentCol].wumpusStatus = Presence.F;

		if (glitterDetected) {
			worldModel[currentRow][currentCol].goldStatus = Presence.T;
		} else {
			worldModel[currentRow][currentCol].goldStatus = Presence.F;
		}

		if (!breezeDetected) {
			updateAdjacentLocations(DangerType.PIT, Presence.F);
		} else {
			updateAdjacentLocations(DangerType.PIT, Presence.P);
		}

		if (!stenchDetected) {
			updateAdjacentLocations(DangerType.WUMPUS, Presence.F);
		} else {
			updateAdjacentLocations(DangerType.WUMPUS, Presence.P);
		}

		if (screamHeard) {
			for (int i = 0; i < gridSize; i++) {
				for (int j = 0; j < gridSize; j++) {
					worldModel[i][j].wumpusStatus = Presence.F;
				}
			}
		}
	}

	// Based on current state of the world, returns the next action to be performed
	public int determineNextAction() {
		int nextAction = Action.NO_OP;
		int currentRow = agentState.position[0];
		int currentCol = agentState.position[1];

		if (worldModel[currentRow][currentCol].goldStatus == Presence.T) {
			return Action.GRAB;
		}

		ArrayList<Location>[] neighborCategories = categorizeNeighbors();
		ArrayList<Location> safeLocations = neighborCategories[0];
		ArrayList<Location> dangerousLocations = neighborCategories[1];
		ArrayList<Location> unknownLocations = neighborCategories[2];
		ArrayList<Location> wumpusLocations = neighborCategories[3];
		ArrayList<Location> pitLocations = neighborCategories[4];
		int totalNeighborCount = safeLocations.size() + dangerousLocations.size() + unknownLocations.size();

		// Surrounded by unsafe locations
		if (dangerousLocations.size() == totalNeighborCount) {
			if (agentState.hasArrow && !breezeDetected) {
				return Action.SHOOT;
			} else {
				return Action.NO_OP;
			}
		}

		// Wumpus in one or more locations and agent has arrow
		if (wumpusLocations.size() == 1 && agentState.hasArrow) {
			// Wumpus location known
			return getActionForLocation(wumpusLocations.get(0), Action.SHOOT);
		} else if (dangerousLocations.size() >= 1 && agentState.hasArrow && stenchDetected) {
			// Wumpus location unknown but in one of neighboring squares
			for (Location location : dangerousLocations) {
				if (location.pitStatus == Presence.T)
					continue;
				else
					return getActionForLocation(location, Action.SHOOT);
			}
		}

		// Only one location is safe
		if (safeLocations.size() == 1) {
			return getActionForLocation(safeLocations.get(0), Action.GO_FORWARD);
		}

		// More than one safe locations to move towards
		if (safeLocations.size() > 1) {
			for (Location location : safeLocations) {
				if (isGoldPossiblyInDirection(location.rowIndex, location.colIndex) == Presence.U) {
					return getActionForLocation(location, Action.GO_FORWARD);
				}
			}
			// None of the direction have a gold
			// Move in direction which does not have a pit

			Location firstSafeLocation = safeLocations.get(0);
			for (Location location : safeLocations) {
				if (location.utilityValue == 50)
					return getActionForLocation(location, Action.GO_FORWARD);
			}
			return getActionForLocation(firstSafeLocation, Action.GO_FORWARD);
		}

		return nextAction;
	}

	// Based on the next action to be taken update the current world Model
	public void executeAction(int nextAction) {
		int currentRow = agentState.position[0];
		int currentCol = agentState.position[1];
		if (nextAction == Action.GO_FORWARD) {
			updateAgentPosition();
		} else if (nextAction == Action.TURN_LEFT) {
			agentState.orientation = turnOptions.get(agentState.orientation)[0];
		} else if (nextAction == Action.TURN_RIGHT) {
			agentState.orientation = turnOptions.get(agentState.orientation)[1];
		} else if (nextAction == Action.SHOOT) {
			agentState.hasArrow = false;
			int[] directionVector = new int[]{movementVectors.get(agentState.orientation)[0], movementVectors.get(agentState.orientation)[1]};
			int[] stepVector = new int[]{directionVector[0], directionVector[1]};
			while(isValidLocation(stepVector)) {
				worldModel[agentState.position[0] + stepVector[0]][agentState.position[1] + stepVector[1]].wumpusStatus = Presence.F;
				stepVector[0] = directionVector[0] + stepVector[0];
				stepVector[1] = directionVector[1] + stepVector[1];
			}
		}
	}

	// Returns True - If any location ahead has a pit or wumpus
	private boolean isDangerInDirection(int row, int col) {
		int[] offset = new int[2];
		offset[0] = row - agentState.position[0];
		offset[1] = col - agentState.position[1];
		int[] directionVector = new int[]{offset[0], offset[1]};

		while (isValidLocation(offset)) {
			Location location = worldModel[row][col];
			if (location.pitStatus == Presence.P || location.pitStatus == Presence.T ||
					location.wumpusStatus == Presence.P || location.wumpusStatus == Presence.T) {
				return true;
			}
			offset[0] += directionVector[0];
			offset[1] += directionVector[1];
			row = agentState.position[0] + offset[0];
			col = agentState.position[1] + offset[1];
		}
		return false;
	}

	// Returns True - If any location ahead has Gold and it is not
	// Co-Located with a pit or wumpus
	private Presence isGoldPossiblyInDirection(int row, int col) {
		int[] offset = new int[2];
		int[] directionVector = new int[2];
		directionVector[0] = row - agentState.position[0];
		directionVector[1] = col - agentState.position[1];
		offset[0] = row - agentState.position[0];
		offset[1] = col - agentState.position[1];

		while (isValidLocation(offset)) {
			Location location = worldModel[row][col];
			if (location.goldStatus == Presence.U) {
				if (location.pitStatus == Presence.P || location.pitStatus == Presence.T) {
					return Presence.F;
				}
				return Presence.U;
			}
			offset[0] += directionVector[0];
			offset[1] += directionVector[1];
			row = agentState.position[0] + offset[0];
			col = agentState.position[1] + offset[1];
		}
		return Presence.F;
	}

	// Returns Action - TURN_LEFT or TURN_RIGHT if agent not facing the direction to move in
	// Returns Action - nextAction if agent facing the direction to take action in
	private int getActionForLocation(Location targetLocation, int actionToPerform) {
		int rowDifference = targetLocation.rowIndex - agentState.position[0];
		int colDifference = targetLocation.colIndex - agentState.position[1];

		for (Direction direction : possibleDirections) {
			int[] directionVector = movementVectors.get(direction);
			if (rowDifference == directionVector[0] && colDifference == directionVector[1]) {
				if (direction == agentState.orientation) {
					return actionToPerform;
				} else {
					return getTurnAction(agentState.orientation, direction);
				}
			}
		}
		return Action.NO_OP;
	}

	// Based on current direction and next direction, returns action to perform
	// i.e. TURN_LEFT or TURN_RIGHT
	private int getTurnAction(Direction currentDirection, Direction targetDirection) {
		if (currentDirection == Direction.UP || currentDirection == Direction.DOWN) {
			int[] currentVector = movementVectors.get(currentDirection);
			int[] targetVector = movementVectors.get(targetDirection);

			if (currentVector[0] == targetVector[1])
				return Action.TURN_LEFT;
			else if (currentVector[0] == -1 * targetVector[0])
				return Action.TURN_LEFT;
			else if (currentVector[0] == -1 * targetVector[1])
				return Action.TURN_RIGHT;
		} else if (currentDirection == Direction.LEFT || currentDirection == Direction.RIGHT) {
			int[] currentVector = movementVectors.get(currentDirection);
			int[] targetVector = movementVectors.get(targetDirection);
			if (currentVector[1] == targetVector[0])
				return Action.TURN_RIGHT;
			else if (currentVector[1] == -1 * targetVector[1])
				return Action.TURN_LEFT;
			else if (currentVector[1] == -1 * targetVector[0])
				return Action.TURN_LEFT;
		}
		return Action.NO_OP;
	}

	// Based on incoming percepts update the locations
	private void updateAdjacentLocations(DangerType dangerType, Presence presenceStatus) {
		ArrayList<int[]> probableLocations = new ArrayList<int[]>();
		ArrayList<int[]> confirmedLocations = new ArrayList<int[]>();

		for (Direction direction : possibleDirections) {
			int[] directionVector = movementVectors.get(direction);
			if (isValidLocation(directionVector)) {
				Presence resultStatus = updateLocationDangerStatus(directionVector, dangerType, presenceStatus);

				if (resultStatus == Presence.U || resultStatus == Presence.P) {
					probableLocations.add(directionVector);
				}
				if (resultStatus == Presence.T) {
					confirmedLocations.add(directionVector);
				}
			}
		}

		if (probableLocations.size() == 1) {
			int[] offset = probableLocations.get(0);
			int row = agentState.position[0] + offset[0];
			int col = agentState.position[1] + offset[1];
			if (dangerType == DangerType.WUMPUS) {
				worldModel[row][col].wumpusStatus = Presence.T;
				markAllOtherLocationsAsSafe(DangerType.WUMPUS);
			} else if (dangerType == DangerType.PIT) {
				if (confirmedLocations.size() == 0) {
					worldModel[row][col].pitStatus = Presence.T;
					confirmedPitCount += 1;

					if (confirmedPitCount == 2) {
						markAllOtherLocationsAsSafe(DangerType.PIT);
					}
				}
			}
		}
	}

	// Based on incoming percepts update pit and wumpus
	private Presence updateLocationDangerStatus(int[] directionVector, DangerType dangerType, Presence presenceStatus) {
		int row = agentState.position[0] + directionVector[0];
		int col = agentState.position[1] + directionVector[1];

		if (dangerType == DangerType.PIT) {
			if (worldModel[row][col].pitStatus == Presence.U || worldModel[row][col].pitStatus == Presence.P) {
				worldModel[row][col].pitStatus = presenceStatus;
			}
			return worldModel[row][col].pitStatus;
		} else if (dangerType == DangerType.WUMPUS) {
			if (worldModel[row][col].wumpusStatus == Presence.U || worldModel[row][col].wumpusStatus == Presence.P) {
				worldModel[row][col].wumpusStatus = presenceStatus;
			}
			return worldModel[row][col].wumpusStatus;
		}
		return Presence.U;
	}

	// Update Pit or Wumpus to False in all locations
	// If all Pits or Wumpus are discovered
	private void markAllOtherLocationsAsSafe(DangerType dangerType) {
		if(dangerType == DangerType.PIT) {
			for (int i = 0; i < gridSize; i++) {
				for (int j = 0; j < gridSize; j++) {
					if (worldModel[i][j].pitStatus != Presence.T)
						worldModel[i][j].pitStatus = Presence.F;
				}
			}
		} else if (dangerType == DangerType.WUMPUS) {
			for (int i = 0; i < gridSize; i++) {
				for (int j = 0; j < gridSize; j++) {
					if (worldModel[i][j].wumpusStatus != Presence.T)
						worldModel[i][j].wumpusStatus = Presence.F;
				}
			}
		}
	}

	// Returns all neighbors for the current location
	private ArrayList<Location>[] categorizeNeighbors() {
		ArrayList<Location> safeLocations = new ArrayList<Location>();     // Locations which have no pit or wumpus
		ArrayList<Location> dangerousLocations = new ArrayList<Location>(); // Locations which could have pit or wumpus
		ArrayList<Location> unknownLocations = new ArrayList<Location>(); // Locations which are unknown
		ArrayList<Location> wumpusLocations = new ArrayList<Location>(); // Location which have wumpus
		ArrayList<Location> pitLocations = new ArrayList<Location>();    // Locations which have pits

		ArrayList<Direction> directionPriority = new ArrayList<Direction>();
		directionPriority.add(agentState.orientation);

		for (Direction direction : possibleDirections) {
			if (direction != agentState.orientation)
				directionPriority.add(direction);
		}

		for (Direction direction : directionPriority) {
			int[] directionVector = movementVectors.get(direction);
			if (isValidLocation(directionVector)) {
				int row = agentState.position[0] + directionVector[0];
				int col = agentState.position[1] + directionVector[1];
				Location neighbor = worldModel[row][col];

				if (neighbor.pitStatus == Presence.F && neighbor.wumpusStatus == Presence.F) {
					safeLocations.add(neighbor);
				} else if (neighbor.pitStatus == Presence.P || neighbor.wumpusStatus == Presence.P ||
						neighbor.pitStatus == Presence.T || neighbor.wumpusStatus == Presence.T) {
					dangerousLocations.add(neighbor);
					if (neighbor.wumpusStatus == Presence.T) {
						wumpusLocations.add(neighbor);
					} else if (neighbor.pitStatus == Presence.T) {
						pitLocations.add(neighbor);
					}
				} else {
					unknownLocations.add(neighbor);
				}
			}
		}
		ArrayList<Location>[] neighborCategories = new ArrayList[]{safeLocations, dangerousLocations, unknownLocations, wumpusLocations, pitLocations};
		return neighborCategories;
	}

	// Returns True - If location reached on moving in the direction of shift
	// From current location of agent is present inside grid
	private boolean isValidLocation(int[] directionVector) {
		int row = agentState.position[0] + directionVector[0];
		int col = agentState.position[1] + directionVector[1];

		if (row >= 0 && row < gridSize && col >= 0 && col < gridSize) {
			return true;
		}
		return false;
	}

	// Update the current location of the agent based on the action to be performed
	private void updateAgentPosition() {
		int[] directionVector = movementVectors.get(agentState.orientation);
		if (isValidLocation(directionVector)) {
			agentState.position[0] += directionVector[0];
			agentState.position[1] += directionVector[1];
		}
	}

	// Initialize static dictionaries
	private void initializeWorldModel() {
		movementVectors.put(Direction.UP, new int[]{-1, 0});
		movementVectors.put(Direction.DOWN, new int[]{1, 0});
		movementVectors.put(Direction.LEFT, new int[]{0, -1});
		movementVectors.put(Direction.RIGHT, new int[]{0, 1});

		turnOptions.put(Direction.UP, new Direction[]{Direction.LEFT, Direction.RIGHT});
		turnOptions.put(Direction.DOWN, new Direction[]{Direction.RIGHT, Direction.LEFT});
		turnOptions.put(Direction.LEFT, new Direction[]{Direction.DOWN, Direction.UP});
		turnOptions.put(Direction.RIGHT, new Direction[]{Direction.UP, Direction.DOWN});

		for (int i = 0; i < gridSize; i++) {
			for (int j = 0; j < gridSize; j++) {
				worldModel[i][j] = new Location(i, j);
			}
		}
	}

	// public method to return the agent's name
	// do not remove this method
	public String getAgentName() {
		return agentName;
	}
}