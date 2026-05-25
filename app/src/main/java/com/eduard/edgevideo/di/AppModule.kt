package com.eduard.edgevideo.di

import android.content.Context
import androidx.room.Room
import androidx.work.WorkManager
import com.eduard.edgevideo.data.local.AppDatabase
import com.eduard.edgevideo.data.local.PendingEventDao
import com.eduard.edgevideo.data.network.InferenceApi
import com.eduard.edgevideo.data.network.NetworkModule
import dagger.Module
import dagger.Provides
import dagger.hilt.InstallIn
import dagger.hilt.android.qualifiers.ApplicationContext
import dagger.hilt.components.SingletonComponent
import javax.inject.Singleton

@Module
@InstallIn(SingletonComponent::class)
object AppModule {

    @Provides
    @Singleton
    fun provideDatabase(@ApplicationContext ctx: Context): AppDatabase =
        Room.databaseBuilder(ctx, AppDatabase::class.java, "edge_video.db")
            .fallbackToDestructiveMigration()
            .build()

    @Provides
    fun providePendingEventDao(db: AppDatabase): PendingEventDao = db.pendingEventDao()

    @Provides
    @Singleton
    fun provideInferenceApi(): InferenceApi = NetworkModule.api

    @Provides
    fun provideWorkManager(@ApplicationContext ctx: Context): WorkManager =
        WorkManager.getInstance(ctx)
}
