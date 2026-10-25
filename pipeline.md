| Instruction | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [0] lw x1, 0(x10) | IF | ID | EX | MEM | WB |  |  |  |  |
| [1] add x2, x1, x11 |  | IF | ID | ST | EX | MEM | WB |  |  |
| [2] addi x5, x6, 1 |  |  | IF | ST | ID | EX | MEM | WB |  |
| [3] xor x7, x8, x9 |  |  |  |  | IF | ID | EX | MEM | WB |

Cycles: 9; stalls: 1
