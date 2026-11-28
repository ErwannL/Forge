# Build context: repository root. docker build -f apps/api/Dockerfile .
FROM node:22-bookworm-slim AS build
RUN corepack enable
WORKDIR /app
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml tsconfig.base.json ./
COPY packages/shared/package.json packages/shared/
COPY apps/api/package.json apps/api/
RUN pnpm install --frozen-lockfile --filter @forge/api...
COPY packages/shared packages/shared
COPY apps/api apps/api
RUN pnpm --filter @forge/shared build && pnpm --filter @forge/api build \
 && pnpm deploy --filter @forge/api --prod --legacy /out

FROM node:22-bookworm-slim
ENV NODE_ENV=production
WORKDIR /app
COPY --from=build /out .
RUN mkdir -p /data/storage && chown -R node:node /data
USER node
EXPOSE 3000
CMD ["node", "dist/server.js"]
