package com.eduard.edgevideo.data.local

import androidx.room.Dao
import androidx.room.Delete
import androidx.room.Insert
import androidx.room.Query

@Dao
interface PendingEventDao {
    @Insert
    suspend fun insert(event: PendingEventEntity)

    @Query("SELECT * FROM pending_events ORDER BY id ASC")
    suspend fun getAll(): List<PendingEventEntity>

    @Delete
    suspend fun delete(event: PendingEventEntity)

    @Query("SELECT COUNT(*) FROM pending_events")
    suspend fun count(): Int

    @Query("DELETE FROM pending_events")
    suspend fun deleteAll()
}
