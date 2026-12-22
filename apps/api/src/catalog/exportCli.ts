import { writeFile } from 'node:fs/promises';
import { catalogContract, CONTRACT_PATH } from './contract.js';

await writeFile(CONTRACT_PATH, catalogContract());
