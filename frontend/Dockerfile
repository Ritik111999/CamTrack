# VisionTrack AI — Frontend Dockerfile
FROM node:22-alpine

WORKDIR /app

COPY package.json package-lock.json* ./
RUN npm install

COPY . .

ENV VITE_API_BASE=http://localhost:8000/api
EXPOSE 5173

CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]
