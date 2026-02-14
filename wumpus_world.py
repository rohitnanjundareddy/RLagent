import copy
from argparse import Action
from logging import fatal
from random import random, randint
from tokenize import String

from Tools.demo.sortvisu import steps
from Tools.scripts.texi2html import goodchars

cols=4
rows=4
WUMPUS="W"
PIT="P"
GOLD="G"
max_steps=50
LEFT="LEFT"
RIGHT="RIGHT"
GRAB="GRAB"
GO_FORWARD="GO_FORWARD"
SHOOT="SHOOT"
NO_OP="NO_OP"
UP="UP"
DOWN="DOWN"
END_TRIAL="END_TRIAL"
DEAD_WUMPUS="*"
up_arrow = "\u2191"
down_arrow = "\u2193"
left_arrow = "\u2190"
right_arrow = "\u2192"
def get_new_coordinates():
    not_suitable=True
    i,j=-1,-1
    while not_suitable:
        i = randint(0, 3)
        j = randint(0, 3)
        if [i,j] != [3,0]:
            not_suitable=False
    return i,j
def generate_environemnt():
    new_world=[["" for i in range(rows)] for i in range(cols)]
    i,j=get_new_coordinates()
    new_world[i][j]+=WUMPUS
    i,j=get_new_coordinates()
    new_world[i][j]+=PIT
    i,j=get_new_coordinates()
    new_world[i][j]+=PIT
    i = randint(0, 3)
    j = randint(0, 3)
    GOLD_LOCATION=True
    while GOLD_LOCATION:
        if PIT in new_world[i][j]:
            i=randint(0,3)
            j=randint(0,3)
        else:
            GOLD_LOCATION=False
    new_world[i][j]+=GOLD
    return new_world

actions={0:LEFT,1:RIGHT,2:GRAB,3:SHOOT,4:NO_OP,5:UP,6:DOWN,7:END_TRIAL}

def get_elements(world, pos, direction):
    i, j = pos
    n = len(world)
    m = len(world[0])

    if direction == RIGHT:
        return world[i][j:]        # same row, columns j to end
    elif direction == LEFT:
        return world[i][:j+1][::-1]  # same row, columns up to j reversed
    elif direction == DOWN:
        return [world[x][j] for x in range(i, n)]  # same column, rows i to end
    elif direction == UP:
        return [world[x][j] for x in range(i, -1, -1)]  # same column, rows up
    else:
        print("error in get_element: "+direction+" for the position: ", pos)

def check_opposite_direction(old_dir, new_dir):
    if (old_dir==LEFT and new_dir==RIGHT) or (old_dir==RIGHT and new_dir==LEFT):
        return True
    elif (old_dir==UP and new_dir==DOWN) or (new_dir==UP and old_dir==DOWN):
        return True
    else:
        return False




def execute_action(pos, world_c, action_c, direction_c, score_c, endgame_c, screem_c, bump_c, steps_c, old_direction):
    r,c=pos.copy()
    if action_c==LEFT:
        if c-1>=0:
            pos[1]-=1
        direction_c=LEFT
    elif action_c==RIGHT:
        if c+1<4:
            pos[1]+=1
        direction_c=RIGHT
    elif action_c==UP:
        if r-1>=0:
            pos[0]-=1
        direction_c=UP
    elif action_c==DOWN:
        if r+1<4:
            pos[0]+=1
        direction_c=DOWN
    elif action_c==GRAB:
        if GOLD in world_c[pos[0]][pos[1]]:
            score_c+=1000
            endgame_c=True
    elif action_c==SHOOT:
        steps_c+=1
        score_c-=10
        idx=-1
        if direction_c == LEFT and WUMPUS in get_elements(world_c, pos, direction_c):
            row = world_c[pos[0]][:pos[1] + 1]
            idx = len(row) - 1 - row[::-1].index(WUMPUS)
            world_c[pos[0]][idx].replace(WUMPUS, DEAD_WUMPUS)
            screem_c = True

        elif direction_c == RIGHT and WUMPUS in get_elements(world_c, pos, direction_c):
            row = world_c[pos[0]][pos[1]:]
            idx = pos[1] + row.index(WUMPUS)
            world_c[pos[0]][idx].replace(WUMPUS, DEAD_WUMPUS)
            screem_c = True

        elif direction_c == UP and WUMPUS in get_elements(world_c, pos, direction_c):
            col = [world_c[x][pos[1]] for x in range(0, pos[0] + 1)]
            idx = len(col) - 1 - col[::-1].index(WUMPUS)
            world_c[idx][pos[1]].replace(WUMPUS, DEAD_WUMPUS)
            screem_c = True

        elif direction_c == DOWN and WUMPUS in get_elements(world_c, pos, direction_c):
            col = [world_c[x][pos[1]] for x in range(pos[0], len(world_c))]
            idx = pos[0] + col.index(WUMPUS)
            world_c[idx][pos[1]].replace(WUMPUS, DEAD_WUMPUS)
            screem_c = True

    if action_c==LEFT or action_c==RIGHT or action_c==UP or action_c==DOWN:
        if old_direction == direction_c:
            steps_c +=1
        elif check_opposite_direction(old_direction, direction_c):
            steps_c+=3
        else:
            steps_c+=2
        if WUMPUS in world_c[pos[0]][pos[1]] or PIT in world_c[pos[0]][pos[1]]:
            if old_direction==direction_c:
                score_c-=1001
            elif check_opposite_direction(old_direction, direction_c):
                score_c-=1003
            else:
                score_c-=1002
            endgame_c=True
        else:
            if old_direction == direction_c:
                score_c -= 1
            elif check_opposite_direction(old_direction, direction_c):
                score_c -= 3
            else:
                score_c -= 2
    elif action_c==GRAB:
        steps_c+=1
        score_c-=1
    if [r,c]==pos:
        bump_c == True
    old_direction=direction_c
    return pos, world_c, direction_c, score_c, endgame_c, screem_c, bump_c, steps_c

def observations_new_position(world, position):
    glitter=True if GOLD in world[position[0]][position[1]] else False
    stench=False
    breeze=False
    if position[0]+1<rows:
        if WUMPUS in world[position[0]+1][position[1]]:
            stench=True
        if PIT in world[position[0]+1][position[1]]:
            breeze=True
    if position[0]-1>=0:
        if WUMPUS in world[position[0]-1][position[1]]:
            stench=True
        if PIT in world[position[0 ]-1][position[1]]:
            breeze=True
    if position[1]+1<cols:
        if WUMPUS in world[position[0]][position[1]+1]:
            stench=True
        if PIT in world[position[0]][position[1]+1]:
            breeze=True
    if position[1]-1>=0:
        if WUMPUS in world[position[0]][position[1]-1]:
            stench=True
        if PIT in world[position[0]][position[1]-1]:
            breeze=True
    return glitter, breeze, stench

def printworld(world, position, direction):
    new_world_l=copy.deepcopy(world)
    if direction==LEFT:
        new_world_l[position[0]][position[1]]+=left_arrow
    elif direction==RIGHT:
        new_world_l[position[0]][position[1]]+=right_arrow
    elif direction==UP:
        new_world_l[position[0]][position[1]] += up_arrow
    elif direction==DOWN:
        new_world_l[position[0]][position[1]] += down_arrow
    pst="*---*"+"---*"*3+"\n"
    for items in new_world_l:
        # print("1")
        processed_list = []
        for item in items:
            if item != "":
                processed_list.append(item+" "*(3-len(item)))
            else:
                processed_list.append("   ")
        # print(processed_list)
        pst+="|" + "|".join(processed_list)+"|"+"\n"
        pst += "*---*" + "---*" * 3 + "\n"
    # print(new_world_l)
    # print(world)
    print(pst)



def simulator(world, direction, position):
    steps=0
    endgame=False
    # position=[3,0]
    score=0
    screem=False
    bump=False
    Stench=False
    Breeze=False
    Glitter=False
    old_direction=""
    while not endgame and steps<=50:
        act=randint(0,6)
        action=actions[act]
        print("Action: ", action)
        position, world, direction, score, endgame, screem, bump, steps = execute_action(position, world, action, direction, score, endgame, screem, bump, steps, old_direction)
        Glitter, Breeze, Stench=observations_new_position(world,position)
        printworld(world, position, direction)
        print("Score of the game till now is: ",score)
        print("steps: ", steps)
        if endgame:
            print("final score:  ", score)

if __name__=="__main__":
    new_world=generate_environemnt()
    printworld(new_world,[3,0],RIGHT)
    simulator(new_world, RIGHT, [3,0])





